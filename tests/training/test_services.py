import json
import math

import numpy as np
import pytest
import torch
from test_factories import write_tracker_files, write_training_data, write_training_song

from ancora.data.tokenizer.constants import FRETS_OFFSET
from ancora.model.schemas import ModelConfig
from ancora.model.services import load_model
from ancora.training.schemas import TrainConfig
from ancora.training.services import (
    WindowDataset,
    collate,
    drop_fret_context,
    roll_audio,
    spec_augment,
    train,
)

TINY = {'d_model': 32, 'n_heads': 2, 'encoder_layers': 1, 'decoder_layers': 1, 'ff_dim': 64}


def _frets(tokens):
    return {int(t) - FRETS_OFFSET + 1 for t in tokens if t >= FRETS_OFFSET}


def test_windows_cover_every_chart(tmp_path):
    write_training_song(tmp_path, 's')
    data = WindowDataset(tmp_path, ['s', 'missing'], 'mel', 4, train=False)
    assert sorted((d, s) for _, d, s, _ in data.items) == [
        (d, s) for d in ('expert', 'medium') for s in (0, 4, 8)
    ]
    batch = collate([data[i] for i in range(len(data))])
    assert batch['audio'].shape == (6, 4 * 48, 80)
    assert batch['tokens'].shape[0] == 6 and batch['difficulty'].tolist().count(1) == 3


def test_tracker_windows_use_tracker_beats_tokens_and_mel(tmp_path):
    write_training_song(tmp_path, 's')
    beats = write_tracker_files(tmp_path, 's')
    write_training_song(tmp_path, 'no_tracker')
    data = WindowDataset(tmp_path, ['s', 'no_tracker'], 'mel', 4, train=False, beats='tracker')
    assert sorted((song, d, s) for song, d, s, _ in data.items) == [
        ('s', 'medium', 0),
        ('s', 'medium', 4),
    ]
    assert np.array_equal(data.audio['s'][1], beats)
    mel = np.load(tmp_path / 'tokens' / 's' / 'mel_beat48_tracker.npy')
    assert torch.equal(data[0]['audio'][:48], torch.as_tensor(mel[:48].astype(np.float32)))


def test_lane_shift_moves_the_whole_window(tmp_path):
    write_training_song(tmp_path, 's', frets=(2,))
    torch.manual_seed(0)
    data = WindowDataset(tmp_path, ['s'], 'mel', 4, train=True, lane_shift_p=1.0)
    shifted = [_frets(data[i]['tokens'].numpy()) for i in range(len(data))]
    assert all(f in (set(), {1}, {4}) for f in shifted)
    assert {1} in shifted and {4} in shifted


def test_fret_dropout_swaps_frets_within_each_window():
    torch.manual_seed(0)
    row_a = [1, 3, 4, FRETS_OFFSET, 5, FRETS_OFFSET + 1, 3, 6, FRETS_OFFSET + 3] * 20
    row_b = [1, 3, 4, FRETS_OFFSET + 7, 3, 5, FRETS_OFFSET + 15] + [0] * (len(row_a) - 7)
    no_frets = [1, 3, 3, 3] + [0] * (len(row_a) - 4)
    tokens = torch.tensor([row_a, row_b, no_frets])
    assert torch.equal(drop_fret_context(tokens, 0.0), tokens)
    out = drop_fret_context(tokens, 1.0)
    is_fret = tokens >= FRETS_OFFSET
    assert torch.equal(out[~is_fret], tokens[~is_fret])
    for row, new in zip(tokens, out, strict=True):
        assert set(new[row >= FRETS_OFFSET].tolist()) <= set(row[row >= FRETS_OFFSET].tolist())
    assert not torch.equal(out[0], tokens[0])


def test_spec_augment_stays_inside_the_audio():
    torch.manual_seed(0)
    mel = torch.randn(96, 80)
    original = mel.clone()
    out = spec_augment(mel, 60)
    assert torch.equal(mel, original)
    assert out.shape == mel.shape and not torch.equal(out[:60], mel[:60])
    assert torch.equal(out[60:], mel[60:])


def test_spec_augment_only_changes_mel_training_windows(tmp_path):
    write_training_song(tmp_path, 's')
    plain = WindowDataset(tmp_path, ['s'], 'mel', 4, train=False)
    val = WindowDataset(tmp_path, ['s'], 'mel', 4, train=False, augment=True)
    codes = WindowDataset(tmp_path, ['s'], 'encodec', 4, train=True, augment=True)
    mel = WindowDataset(tmp_path, ['s'], 'mel', 4, train=True, augment=True)
    assert torch.equal(val[0]['audio'], plain[0]['audio'])
    assert not codes.augment and mel.augment


def _metrics(out):
    return [json.loads(line) for line in (out / 'metrics.jsonl').read_text().splitlines()]


@pytest.mark.parametrize('features', ['mel', 'encodec'])
def test_train_writes_checkpoints_and_metrics(tmp_path, features):
    write_training_data(tmp_path / 'data')
    out = tmp_path / 'run'
    best = train(
        tmp_path / 'data',
        out,
        ModelConfig(features=features, window_beats=4, **TINY),
        TrainConfig(
            epochs=2, batch_size=4, warmup_steps=2, fret_dropout=0.5, num_workers=0, device='cpu'
        ),
    )
    lines = _metrics(out)
    assert [m['epoch'] for m in lines] == [1, 2]
    assert all(math.isfinite(m['train_loss']) and math.isfinite(m['val_loss']) for m in lines)
    assert all(math.isfinite(m['val_audio_gap']) for m in lines)
    assert all(0.0 <= m['val_f1'] <= 1.0 for m in lines)
    assert (out / 'last.pt').exists() and best == out / 'best.pt'
    assert (out / 'best_gap.pt').exists()
    assert load_model(best).config.features == features


@pytest.mark.parametrize('beats', ['tracker', 'tracker16'])
def test_train_on_tracker_beats(tmp_path, beats):
    write_training_data(tmp_path / 'data', tracker=True)
    out = tmp_path / 'run'
    train(
        tmp_path / 'data',
        out,
        ModelConfig(window_beats=4, **TINY),
        TrainConfig(
            epochs=1, batch_size=4, warmup_steps=2, beats=beats, num_workers=0, device='cpu'
        ),
    )
    (metrics,) = _metrics(out)
    assert math.isfinite(metrics['val_loss']) and 0.0 <= metrics['val_f1'] <= 1.0
    assert json.loads((out / 'config.json').read_text())['train']['beats'] == beats


def test_training_stops_when_checks_stop_improving(tmp_path):
    write_training_data(tmp_path / 'data')
    out = tmp_path / 'run'
    train(
        tmp_path / 'data',
        out,
        ModelConfig(window_beats=4, **TINY),
        TrainConfig(
            epochs=5,
            batch_size=4,
            lr=0.0,
            eval_every=1,
            patience=1,
            val_f1_songs=0,
            spec_augment=True,
            num_workers=0,
            device='cpu',
        ),
    )
    assert [m['step'] for m in _metrics(out)] == [1, 2]
    assert (out / 'best.pt').exists()


def test_train_with_a_per_difficulty_beat_weight(tmp_path):
    write_training_data(tmp_path / 'data')
    out = tmp_path / 'run'
    config = TrainConfig(
        epochs=1,
        batch_size=4,
        warmup_steps=2,
        beat_weight=(2.0, 1.0, 2.0, 1.0),
        num_workers=0,
        device='cpu',
    )
    train(tmp_path / 'data', out, ModelConfig(window_beats=4, **TINY), config)
    (metrics,) = _metrics(out)
    assert math.isfinite(metrics['train_loss'])
    assert json.loads((out / 'config.json').read_text())['train']['beat_weight'] == [2, 1, 2, 1]


def test_train_logs_test_loss_every_other_check(tmp_path):
    data = tmp_path / 'data'
    write_training_data(data)
    split = json.loads((data / 'dataset_split.json').read_text())
    (data / 'dataset_split.json').write_text(json.dumps({**split, 'test': split['val']}))
    out = tmp_path / 'run'
    train(
        data,
        out,
        ModelConfig(window_beats=4, **TINY),
        TrainConfig(
            epochs=4, batch_size=4, warmup_steps=2, patience=0, num_workers=0, device='cpu'
        ),
    )
    lines = _metrics(out)
    assert ['test_loss' in m for m in lines] == [False, True, False, True]
    assert all(math.isfinite(m['test_loss']) for m in lines if 'test_loss' in m)


def test_roll_audio_gives_each_window_another_windows_audio():
    batch = {
        'audio': torch.arange(3.0)[:, None, None].expand(3, 2, 2),
        'audio_mask': torch.tensor([[False, False], [False, True], [False, False]]),
        'tokens': torch.arange(3)[:, None],
    }
    rolled = roll_audio(batch)
    assert rolled['audio'][:, 0, 0].tolist() == [2.0, 0.0, 1.0]
    assert rolled['audio_mask'][2].tolist() == [False, True]
    assert torch.equal(rolled['tokens'], batch['tokens'])
