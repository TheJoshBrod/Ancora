import json
import logging
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ancora.data.chart.constants import DIFFICULTIES, MAX_FRET
from ancora.data.tokenizer.constants import BEAT, FRETS_OFFSET, PAD, SUBDIV
from ancora.data.tokenizer.services import detokenize, lane_shift, times_from_beat_positions
from ancora.eval.services import score_chart
from ancora.model.constants import BEAT_SYNCED_FEATURES, FEATURE_FILES
from ancora.model.schemas import ModelConfig
from ancora.model.services import (
    ChartModel,
    audio_window,
    chart_loss,
    chart_song,
    save_model,
    token_window,
)
from ancora.training.constants import (
    BEAT_FILES,
    SPEC_FREQ_MASK_BINS,
    SPEC_FREQ_MASKS,
    SPEC_MAX_GAIN_DB,
    SPEC_TIME_MASK_BEATS,
    SPEC_TIME_MASKS,
    TEST_LOSS_EVERY_CHECKS,
)
from ancora.training.schemas import TrainConfig

logger = logging.getLogger(__name__)


def _uniform_int(high):
    return int(torch.randint(max(1, high), ()))


def spec_augment(mel, n_valid):
    mel = mel.clone()
    gain_db = (2 * float(torch.rand(())) - 1) * SPEC_MAX_GAIN_DB
    mel[:n_valid] += gain_db * math.log(10) / 10
    fill = float(mel[:n_valid].mean()) if n_valid else 0.0
    max_width = int(SPEC_TIME_MASK_BEATS * SUBDIV)
    for _ in range(SPEC_TIME_MASKS):
        width = _uniform_int(max_width + 1)
        start = _uniform_int(n_valid - width + 1)
        mel[start : start + width] = fill
    for _ in range(SPEC_FREQ_MASKS):
        width = _uniform_int(SPEC_FREQ_MASK_BINS + 1)
        start = _uniform_int(mel.shape[1] - width + 1)
        mel[:n_valid, start : start + width] = fill
    return mel


def load_song(song_dir, features, beats):
    beat_file, beat_key, token_file = BEAT_FILES[beats]
    suffix = '_tracker' if beats != 'chart' and features in BEAT_SYNCED_FEATURES else ''
    feature_path = song_dir / f'{FEATURE_FILES[features]}{suffix}.npy'
    for path in (feature_path, song_dir / beat_file):
        if not path.exists():
            logger.warning("Skipping %s: no %s", song_dir.name, path.name)
            return None
    return (
        np.load(feature_path, mmap_mode='r'),
        np.load(song_dir / beat_file)[beat_key],
        np.load(song_dir / token_file),
    )


class WindowDataset(Dataset):
    def __init__(
        self,
        data_dir,
        song_ids,
        features,
        window_beats,
        train,
        lane_shift_p=0.0,
        augment=False,
        beats='chart',
    ):
        self.features, self.window, self.train = features, window_beats, train
        self.lane_shift_p = lane_shift_p
        self.augment = augment and train and features == 'mel'
        self.audio, self.charts, self.items = {}, {}, []
        for song_id in song_ids:
            song = load_song(Path(data_dir) / 'tokens' / song_id, features, beats)
            if song is None:
                continue
            feature_array, beat_times, tokens = song
            self.audio[song_id] = (feature_array, beat_times)
            for d in DIFFICULTIES:
                if f'{d}_{beats}_tokens' not in tokens:
                    continue
                tok = tokens[f'{d}_{beats}_tokens'].astype(np.int64)
                self.charts[song_id, d] = (tok, tokens[f'{d}_{beats}_sustain'].astype(np.int64))
                n_beats = min(int((tok == BEAT).sum()), len(beat_times))
                self.items += [(song_id, d, s, n_beats) for s in range(0, n_beats, window_beats)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        song_id, d, start, n_total = self.items[i]
        if self.train:
            start = min(start + int(torch.randint(self.window, ())), n_total - 1)
        n_beats = min(self.window, n_total - start)
        tokens, sustain = self.charts[song_id, d]
        seq, sus = token_window(tokens, sustain, start, n_beats)
        if self.train and float(torch.rand(())) < self.lane_shift_p:
            shift = 1 if float(torch.rand(())) < 0.5 else -1
            shifted = lane_shift(seq, 0, len(seq), shift, max_fret=MAX_FRET[d])
            seq = seq if shifted is None else shifted
        features, beats = self.audio[song_id]
        audio, mask = audio_window(features, self.features, beats, start, n_beats)
        if self.augment:
            audio = spec_augment(audio, int((~mask).sum()))
        return {
            'audio': audio,
            'audio_mask': mask,
            'tokens': torch.as_tensor(seq),
            'sustain': torch.as_tensor(sus),
            'difficulty': DIFFICULTIES.index(d),
        }


def collate(batch):
    pad = nn.utils.rnn.pad_sequence
    return {
        'audio': pad([b['audio'] for b in batch], batch_first=True),
        'audio_mask': pad([b['audio_mask'] for b in batch], batch_first=True, padding_value=True),
        'tokens': pad([b['tokens'] for b in batch], batch_first=True, padding_value=PAD),
        'sustain': pad([b['sustain'] for b in batch], batch_first=True, padding_value=-1),
        'difficulty': torch.tensor([b['difficulty'] for b in batch]),
    }


def warmup_cosine(step, warmup, total):
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


def drop_fret_context(tokens, p):
    is_fret = tokens >= FRETS_OFFSET
    drop = is_fret & (torch.rand(tokens.shape, device=tokens.device) < p)
    frets_first = tokens.gather(1, torch.sort((~is_fret).int(), dim=1, stable=True).indices)
    pick = (torch.rand(tokens.shape, device=tokens.device) * is_fret.sum(1, keepdim=True)).long()
    return torch.where(drop, frets_first.gather(1, pick), tokens)


def per_difficulty(values, device):
    if len(values) not in (1, len(DIFFICULTIES)):
        raise ValueError(f'need 1 or {len(DIFFICULTIES)} values, got {values}')
    if all(v == 1.0 for v in values):
        return None
    return torch.tensor(values, device=device).expand(len(DIFFICULTIES)).clone()


def batch_loss(model, batch, device, fret_dropout=0.0, beat_weight=None):
    tokens = batch['tokens'].to(device)
    inputs = tokens[:, :-1]
    if fret_dropout:
        inputs = drop_fret_context(inputs, fret_dropout)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        token_logits, sustain_logits = model(
            batch['audio'].to(device),
            batch['audio_mask'].to(device),
            inputs,
            batch['difficulty'].to(device),
        )
    return chart_loss(
        token_logits,
        sustain_logits,
        tokens[:, 1:],
        batch['sustain'][:, :-1].to(device),
        None if beat_weight is None else beat_weight[batch['difficulty'].to(device)],
    )


def roll_audio(batch):
    return {
        **batch,
        'audio': batch['audio'].roll(1, 0),
        'audio_mask': batch['audio_mask'].roll(1, 0),
    }


@torch.no_grad()
def validation_loss(model, loader, device, sustain_weight):
    model.eval()
    totals = [batch_loss(model, b, device) for b in loader]
    model.train()
    if not totals:
        return None
    return float(np.mean([float(t + sustain_weight * s) for t, s in totals]))


@torch.no_grad()
def audio_gap(model, loader, device, sustain_weight):
    model.eval()
    gaps = []
    for batch in loader:
        (real_t, real_s), (rolled_t, rolled_s) = (
            batch_loss(model, b, device) for b in (batch, roll_audio(batch))
        )
        gaps.append(float(rolled_t - real_t + sustain_weight * (rolled_s - real_s)))
    model.train()
    return float(np.mean(gaps)) if gaps else None


def _in_seconds(notes, beats):
    on = times_from_beat_positions([n[0] for n in notes], beats)
    off = times_from_beat_positions([n[0] + n[2] for n in notes], beats)
    return [(float(t), int(n[1]), float(o - t)) for t, o, n in zip(on, off, notes, strict=True)]


def chart_quality(model, data_dir, song_ids, device, beats='chart'):
    model.eval()
    rows = []
    for song_id in song_ids:
        song = load_song(Path(data_dir) / 'tokens' / song_id, model.config.features, beats)
        if song is None:
            continue
        features, beat_times, tokens = song
        for d in DIFFICULTIES:
            if f'{d}_{beats}_tokens' not in tokens:
                continue
            ref_tokens = tokens[f'{d}_{beats}_tokens']
            song_beats = beat_times[: min(int((ref_tokens == BEAT).sum()), len(beat_times))]
            ref = detokenize(ref_tokens, tokens[f'{d}_{beats}_sustain'])
            pred = chart_song(model, features, song_beats, d, device)
            rows.append(
                score_chart(
                    _in_seconds(ref, song_beats),
                    _in_seconds(pred, song_beats),
                    beats=song_beats,
                    offset=0.0,
                    align_offset=0.0,
                )
            )
    model.train()
    if not rows:
        return {}
    return {
        'val_f1': float(np.mean([r['f1'] for r in rows])),
        'val_f1_over_grid': float(np.mean([r['f1_over_grid'] for r in rows])),
        'val_beat_pattern': float(np.mean([r['beat_pattern'] for r in rows])),
        'val_lane_accuracy': float(np.mean([r['lane_accuracy'] for r in rows])),
        'val_contour_accuracy': float(np.mean([r['contour_accuracy'] for r in rows])),
    }


def train(data_dir, out_dir, model_config: ModelConfig, config: TrainConfig):
    torch.manual_seed(config.seed)
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(config.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    split = json.loads((data_dir / 'dataset_split.json').read_text())
    window = model_config.window_beats
    train_set = WindowDataset(
        data_dir,
        split['train'],
        model_config.features,
        window,
        True,
        config.lane_shift_p,
        config.spec_augment,
        config.beats,
    )
    val_set, test_set = (
        WindowDataset(
            data_dir, split.get(name, []), model_config.features, window, False, beats=config.beats
        )
        for name in ('val', 'test')
    )
    loader_kw = {
        'batch_size': config.batch_size,
        'collate_fn': collate,
        'num_workers': config.num_workers,
    }
    train_loader = DataLoader(train_set, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_set, **loader_kw)
    test_loader = DataLoader(test_set, **loader_kw)
    shuffled_val_loader = DataLoader(
        val_set, shuffle=True, generator=torch.Generator().manual_seed(config.seed), **loader_kw
    )
    logger.info("%d train windows, %d val windows", len(train_set), len(val_set))
    beat_weight = per_difficulty(config.beat_weight, device)

    model = ChartModel(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    total_steps = config.epochs * math.ceil(len(train_loader) / config.grad_accum)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: warmup_cosine(s, config.warmup_steps, total_steps)
    )
    (out_dir / 'config.json').write_text(
        json.dumps({'model': asdict(model_config), 'train': asdict(config)}, indent=2) + '\n'
    )

    n_f1 = min(config.val_f1_songs, len(split['val']))
    rng = np.random.default_rng(config.seed)
    f1_songs = sorted(rng.choice(split['val'], size=n_f1, replace=False)) if n_f1 else []

    best, best_gap, since_best, step, n_checks = -math.inf, -math.inf, 0, 0, 0
    token_sum, sustain_sum, n_batches = 0.0, 0.0, 0

    def check(epoch):
        nonlocal best, best_gap, since_best, token_sum, sustain_sum, n_batches, n_checks
        n = max(1, n_batches)
        n_checks += 1
        train_loss = (token_sum + config.sustain_weight * sustain_sum) / n
        val_loss = validation_loss(model, val_loader, device, config.sustain_weight)
        gap = audio_gap(model, shuffled_val_loader, device, config.sustain_weight)
        test_loss = (
            validation_loss(model, test_loader, device, config.sustain_weight)
            if n_checks % TEST_LOSS_EVERY_CHECKS == 0
            else None
        )
        quality = chart_quality(model, data_dir, f1_songs, device, config.beats)
        metrics = {
            'epoch': epoch,
            'step': step,
            'train_token_loss': token_sum / n,
            'train_sustain_loss': sustain_sum / n,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_audio_gap': gap,
            **({} if test_loss is None else {'test_loss': test_loss}),
            **quality,
            'lr': scheduler.get_last_lr()[0],
        }
        token_sum, sustain_sum, n_batches = 0.0, 0.0, 0
        with (out_dir / 'metrics.jsonl').open('a') as f:
            f.write(json.dumps(metrics) + '\n')
        logger.info(
            "epoch %d  step %d  train %.4f  val %s  audio gap %s  test %s  f1 %s  vs grid %s",
            epoch,
            step,
            train_loss,
            'n/a' if val_loss is None else f'{val_loss:.4f}',
            'n/a' if gap is None else f'{gap:+.4f}',
            '-' if test_loss is None else f'{test_loss:.4f}',
            f"{quality['val_f1']:.4f}" if quality else 'n/a',
            f"{quality['val_f1_over_grid']:+.4f}" if quality else 'n/a',
        )
        save_model(model, out_dir / 'last.pt', **metrics)
        if gap is not None and gap > best_gap:
            best_gap = gap
            save_model(model, out_dir / 'best_gap.pt', **metrics)
        loss = train_loss if val_loss is None else val_loss
        score = quality['val_f1_over_grid'] if quality else -loss
        if score > best:
            best, since_best = score, 0
            save_model(model, out_dir / 'best.pt', **metrics)
        else:
            since_best += 1
        return bool(config.patience) and since_best >= config.patience

    stopped = False
    for epoch in range(1, config.epochs + 1):
        for i, batch in enumerate(train_loader):
            token, sustain = batch_loss(model, batch, device, config.fret_dropout, beat_weight)
            ((token + config.sustain_weight * sustain) / config.grad_accum).backward()
            token_sum += float(token.detach())
            sustain_sum += float(sustain.detach())
            n_batches += 1
            if (i + 1) % config.grad_accum == 0 or i + 1 == len(train_loader):
                nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if config.eval_every and step % config.eval_every == 0 and check(epoch):
                    stopped = True
                    break
        if stopped or (not config.eval_every and check(epoch)):
            stopped = True
            break
    if not stopped and config.eval_every and n_batches:
        check(config.epochs)
    if stopped:
        logger.info("Stopped early: no improvement in %d checks", config.patience)
    return out_dir / 'best.pt'
