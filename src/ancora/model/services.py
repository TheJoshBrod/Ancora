from dataclasses import asdict

import numpy as np
import torch
from torch import nn

from ancora.data.chart.constants import DIFFICULTIES, MAX_FRET, OPEN_BIT
from ancora.data.tokenizer.constants import (
    BEAT,
    BOS,
    EOS,
    FRETS_OFFSET,
    PAD,
    POS_OFFSET,
    SUBDIV,
    VOCAB_SIZE,
)
from ancora.data.tokenizer.services import detokenize, times_from_beat_positions
from ancora.model.constants import (
    ENCODEC_BINS,
    ENCODEC_CODEBOOKS,
    ENCODEC_FPS,
    FRET_TOP_P,
    GENERATE_BATCH,
    MEL_BINS,
    MEL_PATCH,
    N_SUSTAIN,
    TIMING_TOP_P,
)
from ancora.model.schemas import ModelConfig


def sinusoid_at(positions, d):
    freqs = 10000 ** (torch.arange(0, d, 2, device=positions.device, dtype=torch.float32) / d)
    angle = positions.float()[..., None] / freqs
    out = torch.zeros(*positions.shape, d, device=positions.device)
    out[..., 0::2] = torch.sin(angle)
    out[..., 1::2] = torch.cos(angle)
    return out


def sinusoid(n, d, device):
    return sinusoid_at(torch.arange(n, device=device), d)


def token_times(tokens):
    beat = (torch.cumsum(tokens == BEAT, 1) - 1).clamp(min=0) + (tokens == EOS).long()
    is_pos = (tokens >= POS_OFFSET) & (tokens < FRETS_OFFSET)
    offset = torch.where(is_pos, tokens - POS_OFFSET, 0)
    offset[:, 1:] = torch.where(tokens[:, 1:] >= FRETS_OFFSET, offset[:, :-1], offset[:, 1:])
    return beat * SUBDIV + offset


def beat_distance_bias(token_slices, memory_mask, n_heads):
    slices_per_beat = SUBDIV / MEL_PATCH
    audio_slices = torch.arange(memory_mask.shape[1], device=memory_mask.device)
    beats_away = (token_slices[:, :, None] - audio_slices[None, None]).abs() / slices_per_beat
    slopes = torch.tensor([2.0**-h for h in range(n_heads - 1)] + [0.0], device=memory_mask.device)
    bias = -slopes[None, :, None, None] * beats_away[:, None]
    bias = bias.masked_fill(memory_mask[:, None, None], -torch.inf)
    return bias.flatten(0, 1)


class MelFrontend(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.norm = nn.LayerNorm(MEL_BINS * MEL_PATCH)
        self.proj = nn.Linear(MEL_BINS * MEL_PATCH, d_model)

    def forward(self, mel, mask):
        b, t, f = mel.shape
        t -= t % MEL_PATCH
        patches = mel[:, :t].reshape(b, t // MEL_PATCH, f * MEL_PATCH)
        return self.proj(self.norm(patches)), mask[:, :t].reshape(b, -1, MEL_PATCH).all(-1)


class CodecFrontend(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.embed = nn.Embedding(ENCODEC_CODEBOOKS * ENCODEC_BINS, d_model)
        self.register_buffer('offsets', torch.arange(ENCODEC_CODEBOOKS) * ENCODEC_BINS)

    def forward(self, codes, mask):
        return self.embed(codes + self.offsets).sum(-2), mask


class ChartModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        if (config.time_embed or config.beat_bias) and config.features != 'mel':
            raise ValueError('time_embed and beat_bias need beat-synced mel features')
        self.config = config
        d = config.d_model
        self.frontend = MelFrontend(d) if config.features == 'mel' else CodecFrontend(d)
        self.token_embed = nn.Embedding(VOCAB_SIZE, d, padding_idx=PAD)
        self.difficulty_embed = nn.Embedding(len(DIFFICULTIES), d)
        layer = {
            'd_model': d,
            'nhead': config.n_heads,
            'dim_feedforward': config.ff_dim,
            'dropout': config.dropout,
            'batch_first': True,
            'norm_first': True,
        }
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(**layer),
            config.encoder_layers,
            enable_nested_tensor=False,
        )
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(**layer), config.decoder_layers
        )
        self.norm = nn.LayerNorm(d)
        self.token_head = nn.Linear(d, VOCAB_SIZE)
        self.sustain_head = nn.Linear(d, N_SUSTAIN)

    def encode(self, audio, audio_mask):
        x, mask = self.frontend(audio, audio_mask)
        x = x + sinusoid(x.shape[1], x.shape[2], x.device)
        return self.encoder(x, src_key_padding_mask=mask), mask

    def decode(self, tokens, difficulty, memory, memory_mask):
        n = tokens.shape[1]
        x = (
            self.token_embed(tokens)
            + self.difficulty_embed(difficulty)[:, None]
            + sinusoid(n, self.config.d_model, tokens.device)
        )
        token_slices = token_times(tokens) / MEL_PATCH
        if self.config.time_embed:
            x = x + sinusoid_at(token_slices, self.config.d_model)
        causal = torch.triu(torch.ones(n, n, dtype=torch.bool, device=tokens.device), 1)
        if self.config.beat_bias:
            attend = {
                'memory_mask': beat_distance_bias(token_slices, memory_mask, self.config.n_heads)
            }
        else:
            attend = {'memory_key_padding_mask': memory_mask}
        h = self.decoder(
            x,
            memory,
            tgt_mask=causal,
            tgt_is_causal=True,
            tgt_key_padding_mask=tokens == PAD,
            **attend,
        )
        h = self.norm(h)
        return self.token_head(h), self.sustain_head(h)

    def forward(self, audio, audio_mask, tokens, difficulty):
        memory, mask = self.encode(audio, audio_mask)
        return self.decode(tokens, difficulty, memory, mask)


def chart_loss(token_logits, sustain_logits, targets, sustain_targets, beat_weight=None):
    losses = nn.functional.cross_entropy(
        token_logits.flatten(0, 1).float(), targets.flatten(), ignore_index=PAD, reduction='none'
    )
    weight = (targets != PAD).float()
    if beat_weight is not None:
        no_more_notes = (targets == BEAT) | (targets == EOS)
        weight = weight * torch.where(no_more_notes, beat_weight[:, None], 1.0)
    token = (losses * weight.flatten()).sum() / weight.sum().clamp(min=1)
    sustain_targets = sustain_targets.flatten().long()
    if not (sustain_targets >= 0).any():
        return token, token.new_zeros(())
    sustain = nn.functional.cross_entropy(
        sustain_logits.flatten(0, 1).float(), sustain_targets, ignore_index=-1
    )
    return token, sustain


def save_model(model: ChartModel, path, **extra):
    torch.save(
        {'model_config': asdict(model.config), 'state_dict': model.state_dict(), **extra}, path
    )


def load_model(path, device='cpu') -> ChartModel:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = ChartModel(ModelConfig(**checkpoint['model_config']))
    model.load_state_dict(checkpoint['state_dict'])
    return model.to(device).eval()


def audio_window(features, kind, beat_times_s, start_beat, n_beats):
    if kind == 'mel':
        lo, hi = start_beat * SUBDIV, (start_beat + n_beats) * SUBDIV
        frames = torch.as_tensor(np.asarray(features[lo:hi], dtype=np.float32))
        out = torch.zeros(hi - lo, features.shape[1])
        out[: len(frames)] = frames
        mask = torch.ones(hi - lo, dtype=torch.bool)
        mask[: len(frames)] = False
        return out, mask
    t0, t1 = times_from_beat_positions([start_beat, start_beat + n_beats], beat_times_s)
    n_frames = features.shape[1]
    lo = min(max(int(np.floor(t0 * ENCODEC_FPS)), 0), n_frames - 1)
    hi = max(min(int(np.ceil(t1 * ENCODEC_FPS)), n_frames), lo + 1)
    codes = torch.as_tensor(np.asarray(features[:, lo:hi], dtype=np.int64).T)
    return codes, torch.zeros(len(codes), dtype=torch.bool)


def token_window(tokens, sustain, start_beat, n_beats):
    beat_idx = np.flatnonzero(tokens == BEAT)
    lo = beat_idx[start_beat]
    end = start_beat + n_beats
    hi = beat_idx[end] if end < len(beat_idx) else np.flatnonzero(tokens == EOS)[0]
    seq = np.concatenate([[BOS], tokens[lo:hi], [EOS]]).astype(np.int64)
    sus = np.concatenate([[-1], sustain[lo:hi], [-1]]).astype(np.int64)
    return seq, sus


def _frets_in_range(difficulty):
    lanes = torch.arange(1, VOCAB_SIZE - FRETS_OFFSET + 1, device=difficulty.device) & ~OPEN_BIT
    limits = torch.tensor([1 << MAX_FRET[d] + 1 for d in DIFFICULTIES], device=difficulty.device)
    return lanes[None] < limits[difficulty][:, None]


def _allowed(beats, n_beats, last_pos, after_pos, done, difficulty):
    b = len(beats)
    allowed = torch.zeros(b, VOCAB_SIZE, dtype=torch.bool, device=beats.device)
    free = ~after_pos & ~done
    allowed[:, PAD] = done
    allowed[:, BEAT] = free & (beats < n_beats)
    allowed[:, EOS] = free & (beats == n_beats)
    positions = torch.arange(SUBDIV, device=beats.device)
    allowed[:, POS_OFFSET:FRETS_OFFSET] = (free & (beats >= 1))[:, None] & (
        positions[None] > last_pos[:, None]
    )
    allowed[:, FRETS_OFFSET:] = (after_pos & ~done)[:, None] & _frets_in_range(difficulty)
    return allowed


def sample_top_p(logits, top_p):
    probs, order = logits.softmax(-1).sort(-1, descending=True)
    nucleus = probs.cumsum(-1) - probs < top_p
    return order.gather(-1, torch.multinomial(probs * nucleus, 1)).squeeze(-1)


@torch.no_grad()
def generate(
    model: ChartModel,
    audio,
    audio_mask,
    difficulty,
    n_beats,
    fret_temperature=0.0,
    note_bias=0.0,
    timing_temperature=0.0,
):
    memory, memory_mask = model.encode(audio, audio_mask)
    b, device = audio.shape[0], audio.device
    tokens = torch.full((b, 1), BOS, dtype=torch.long, device=device)
    sustain = torch.full((b, 1), -1, dtype=torch.long, device=device)
    beats = torch.zeros(b, dtype=torch.long, device=device)
    last_pos = torch.full((b,), -1, dtype=torch.long, device=device)
    after_pos = torch.zeros(b, dtype=torch.bool, device=device)
    done = torch.zeros(b, dtype=torch.bool, device=device)
    while not done.all():
        logits, sustain_logits = model.decode(tokens, difficulty, memory, memory_mask)
        last = tokens[:, -1]
        sustain[:, -1] = torch.where(last >= FRETS_OFFSET, sustain_logits[:, -1].argmax(-1), -1)
        allowed = _allowed(beats, n_beats, last_pos, after_pos, done, difficulty)
        masked = logits[:, -1].float().masked_fill(~allowed, -torch.inf)
        masked[:, POS_OFFSET:FRETS_OFFSET] -= note_bias
        nxt = masked.argmax(-1)
        if timing_temperature:
            sampled = sample_top_p(masked / timing_temperature, TIMING_TOP_P)
            nxt = torch.where(after_pos, nxt, sampled)
        if fret_temperature:
            sampled = sample_top_p(masked / fret_temperature, FRET_TOP_P)
            nxt = torch.where(after_pos, sampled, nxt)
        live = ~done
        is_beat, is_eos = live & (nxt == BEAT), live & (nxt == EOS)
        is_pos = live & (nxt >= POS_OFFSET) & (nxt < FRETS_OFFSET)
        beats += is_beat.long()
        last_pos = torch.where(is_beat, -1, torch.where(is_pos, nxt - POS_OFFSET, last_pos))
        after_pos = is_pos
        done |= is_eos
        tokens = torch.cat([tokens, nxt[:, None]], 1)
        sustain = torch.cat([sustain, torch.full_like(nxt[:, None], -1)], 1)
    return tokens, sustain


def chart_song(
    model: ChartModel,
    features,
    beat_times_s,
    difficulty,
    device='cpu',
    fret_temperature=0.0,
    note_bias=0.0,
    timing_temperature=0.0,
):
    window = model.config.window_beats
    n_total = len(beat_times_s)
    starts = list(range(0, n_total, window))
    notes = []
    for i in range(0, len(starts), GENERATE_BATCH):
        batch = starts[i : i + GENERATE_BATCH]
        sizes = [min(window, n_total - s) for s in batch]
        windows = [
            audio_window(features, model.config.features, beat_times_s, s, n)
            for s, n in zip(batch, sizes, strict=True)
        ]
        audio = nn.utils.rnn.pad_sequence([w[0] for w in windows], batch_first=True)
        mask = nn.utils.rnn.pad_sequence(
            [w[1] for w in windows], batch_first=True, padding_value=True
        )
        tokens, sustain = generate(
            model,
            audio.to(device),
            mask.to(device),
            torch.full((len(batch),), DIFFICULTIES.index(difficulty), device=device),
            torch.tensor(sizes, device=device),
            fret_temperature,
            note_bias,
            timing_temperature,
        )
        for start, tok, sus in zip(batch, tokens.cpu().numpy(), sustain.cpu().numpy(), strict=True):
            notes += [(start + beat, frets, s) for beat, frets, s in detokenize(tok, sus)]
    return notes
