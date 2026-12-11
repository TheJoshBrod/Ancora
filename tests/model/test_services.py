import itertools

import numpy as np
import pytest
import torch
from test_factories import write_training_song

from ancora.data.chart.constants import DIFFICULTIES, MAX_FRET, OPEN_BIT
from ancora.data.tokenizer.constants import (
    BEAT,
    BOS,
    EOS,
    FRETS_OFFSET,
    POS_OFFSET,
    SUBDIV,
    VOCAB_SIZE,
)
from ancora.data.tokenizer.services import detokenize
from ancora.model.schemas import ModelConfig
from ancora.model.services import (
    ChartModel,
    audio_window,
    beat_distance_bias,
    chart_loss,
    generate,
    sample_top_p,
    token_times,
    token_window,
)

TINY = {'d_model': 32, 'n_heads': 2, 'encoder_layers': 1, 'decoder_layers': 1, 'ff_dim': 64}


def _song(tmp_path):
    beats = write_training_song(tmp_path, 's')
    song_dir = tmp_path / 'tokens' / 's'
    tokens = np.load(song_dir / 'tokens.npz')
    mel = np.load(song_dir / 'mel_beat48.npy')
    codes = np.load(song_dir / 'audio_codes.npy')
    return beats, tokens['medium_chart_tokens'], tokens['medium_chart_sustain'], mel, codes


def test_token_window_cuts_at_beats(tmp_path):
    _, tokens, sustain, _, _ = _song(tmp_path)
    seq, sus = token_window(tokens, sustain, 2, 4)
    assert seq[0] == BOS and seq[-1] == EOS and (seq == BEAT).sum() == 4
    assert detokenize(seq, sus) == [(b, f, 0.5) for b, f in [(0, 4), (1, 1), (2, 2), (3, 4)]]
    tail, _ = token_window(tokens, sustain, 10, 4)
    assert (tail == BEAT).sum() == 2 and tail[-1] == EOS


def test_audio_windows(tmp_path):
    beats, _, _, mel, codes = _song(tmp_path)
    window, mask = audio_window(mel, 'mel', beats, 8, 4)
    assert window.shape == (4 * SUBDIV, 80)
    assert not mask[: 3 * SUBDIV + 1].any() and mask[3 * SUBDIV + 1 :].all()
    window, mask = audio_window(codes, 'encodec', beats, 2, 4)
    assert window.shape == (150, 8) and not mask.any()
    assert torch.equal(window[0], torch.as_tensor(codes[:, 150].astype(np.int64)))


def test_sample_top_p_keeps_only_the_nucleus():
    torch.manual_seed(0)
    logits = torch.log(torch.tensor([[0.05, 0.92, 0.03], [0.5, 0.3, 0.2]]))
    draws = torch.stack([sample_top_p(logits, 0.9) for _ in range(500)])
    assert (draws[:, 0] == 1).all()
    assert set(draws[:, 1].tolist()) == {0, 1, 2}


@pytest.mark.parametrize(
    ('features', 'fret_temperature', 'timing_temperature'),
    [('mel', 0.0, 0.0), ('encodec', 0.0, 0.0), ('mel', 1.0, 0.0), ('mel', 1.0, 1.0)],
)
def test_generate_follows_the_grammar(tmp_path, features, fret_temperature, timing_temperature):
    beats, _, _, mel, codes = _song(tmp_path)
    torch.manual_seed(0)
    model = ChartModel(ModelConfig(features=features, window_beats=4, **TINY)).eval()
    feats = mel if features == 'mel' else codes
    windows = [audio_window(feats, features, beats, s, 4) for s in (0, 4)]
    audio = torch.nn.utils.rnn.pad_sequence([w[0] for w in windows], batch_first=True)
    mask = torch.nn.utils.rnn.pad_sequence(
        [w[1] for w in windows], batch_first=True, padding_value=True
    )
    tokens, sustain = generate(
        model,
        audio,
        mask,
        torch.tensor([0, 3]),
        torch.tensor([4, 3]),
        fret_temperature,
        timing_temperature=timing_temperature,
    )
    rows = zip(tokens.tolist(), sustain.tolist(), (4, 3), ('easy', 'expert'), strict=True)
    for row, sus, n_beats, difficulty in rows:
        row = row[: row.index(EOS) + 1]
        assert row[0] == BOS and row.count(BEAT) == n_beats and row[1] == BEAT
        last_pos = -1
        for prev, tok in itertools.pairwise(row):
            is_pos = POS_OFFSET <= tok < FRETS_OFFSET
            assert (tok >= FRETS_OFFSET) == (POS_OFFSET <= prev < FRETS_OFFSET)
            if tok == BEAT:
                last_pos = -1
            elif is_pos:
                assert tok - POS_OFFSET > last_pos
                last_pos = tok - POS_OFFSET
        assert all(s >= 0 for t, s in zip(row, sus, strict=False) if t >= FRETS_OFFSET)
        lane_masks = [(t - FRETS_OFFSET + 1) & ~OPEN_BIT for t in row if t >= FRETS_OFFSET]
        assert all(m < 1 << MAX_FRET[difficulty] + 1 for m in lane_masks)


def test_token_times_count_beats_and_positions():
    tokens = torch.tensor(
        [
            [
                BOS,
                BEAT,
                POS_OFFSET + 12,
                FRETS_OFFSET + 1,
                BEAT,
                BEAT,
                POS_OFFSET,
                FRETS_OFFSET + 2,
                EOS,
            ]
        ]
    )
    assert token_times(tokens).tolist() == [
        [0, 0, 12, 12, SUBDIV, 2 * SUBDIV, 2 * SUBDIV, 2 * SUBDIV, 3 * SUBDIV]
    ]


@pytest.mark.parametrize(
    ('time_embed', 'beat_bias'), [(False, False), (True, False), (False, True)]
)
def test_model_memorizes_one_window(tmp_path, time_embed, beat_bias):
    beats, tokens, sustain, mel, _ = _song(tmp_path)
    torch.manual_seed(0)
    model = ChartModel(
        ModelConfig(window_beats=4, dropout=0.0, time_embed=time_embed, beat_bias=beat_bias, **TINY)
    )
    audio, mask = (x[None] for x in audio_window(mel, 'mel', beats, 0, 4))
    seq, sus = (torch.as_tensor(x)[None] for x in token_window(tokens, sustain, 0, 4))
    difficulty = torch.tensor([DIFFICULTIES.index('medium')])
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(300):
        token_loss, sustain_loss = chart_loss(
            *model(audio, mask, seq[:, :-1], difficulty), seq[:, 1:], sus[:, :-1]
        )
        optimizer.zero_grad()
        (token_loss + sustain_loss).backward()
        optimizer.step()
    model.eval()
    out, out_sus = generate(model, audio, mask, difficulty, torch.tensor([4]))
    assert detokenize(out[0].numpy(), out_sus[0].numpy()) == detokenize(seq[0], sus[0])


def test_note_bias_writes_fewer_notes(tmp_path):
    beats, _, _, mel, _ = _song(tmp_path)
    torch.manual_seed(0)
    model = ChartModel(ModelConfig(window_beats=4, **TINY)).eval()
    audio, mask = (x[None] for x in audio_window(mel, 'mel', beats, 0, 4))
    args = (model, audio, mask, torch.tensor([3]), torch.tensor([4]))

    def n_notes(bias):
        return int((generate(*args, note_bias=bias)[0] >= FRETS_OFFSET).sum())

    assert n_notes(-20.0) > 0 and n_notes(20.0) == 0
    assert n_notes(-20.0) >= n_notes(0.0) >= n_notes(20.0)


def test_beat_weight_raises_the_cost_of_missing_a_beat():
    logits = torch.zeros(1, 2, VOCAB_SIZE)
    targets = torch.tensor([[BEAT, POS_OFFSET]])
    sustain = torch.full((1, 2), -1)
    plain, _ = chart_loss(logits, logits[..., :1], targets, sustain)
    weighted, _ = chart_loss(logits, logits[..., :1], targets, sustain, torch.tensor([3.0]))
    assert torch.isclose(plain, weighted)
    logits[0, 1, POS_OFFSET] = 5.0
    plain, _ = chart_loss(logits, logits[..., :1], targets, sustain)
    weighted, _ = chart_loss(logits, logits[..., :1], targets, sustain, torch.tensor([3.0]))
    assert weighted > plain


def test_beat_distance_bias_favours_nearby_audio_and_hides_padding():
    token_slices = torch.tensor([[0.0, 12.0]])
    memory_mask = torch.tensor([[False] * 24 + [True] * 2])
    bias = beat_distance_bias(token_slices, memory_mask, n_heads=2)
    assert bias.shape == (2, 2, 26)
    assert bias[0, 1, 12] == 0 and bias[0, 1, 0] == -1 and bias[0, 0, 23] < bias[0, 0, 1]
    assert (bias[1, :, :24] == 0).all()
    assert torch.isinf(bias[:, :, 24:]).all()
