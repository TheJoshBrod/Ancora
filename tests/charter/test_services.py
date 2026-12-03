import numpy as np
import pytest
import torch
from test_factories import write_training_data

from ancora.charter.constants import ONSET_STYLES
from ancora.charter.services import build_charter
from ancora.data.audio.constants import SR
from ancora.model.schemas import ModelConfig
from ancora.training.schemas import TrainConfig
from ancora.training.services import train

BEATS = 1.0 + 0.5 * np.arange(20)
N_HITS = 16


def _tones(freqs, seconds=11.0):
    wave = np.zeros(int(SR * seconds))
    t = np.arange(int(SR * 0.08)) / SR
    for beat, freq in zip(BEATS[:N_HITS], freqs, strict=True):
        start = int(beat * SR)
        wave[start : start + len(t)] += np.sin(2 * np.pi * freq * t) * np.exp(-t * 30)
    return torch.from_numpy(wave).float().unsqueeze(0)


@pytest.mark.parametrize('difficulty', list(ONSET_STYLES))
def test_notes_land_on_the_hits(difficulty):
    notes = build_charter('onset').chart(_tones([440] * N_HITS), BEATS, difficulty)
    assert [n[0] for n in notes] == list(range(N_HITS))
    lanes_allowed = (1 << ONSET_STYLES[difficulty].n_lanes) - 1
    assert all(f and f & ~lanes_allowed == 0 for _, f, _ in notes)
    assert all(s == 0 for _, _, s in notes)


def test_lanes_follow_pitch_and_chords_go_to_loud_notes():
    notes = build_charter('onset').chart(_tones([220, 1760] * (N_HITS // 2)), BEATS, 'expert')
    lowest = [(f & -f).bit_length() - 1 for _, f, _ in notes]
    assert all(lowest[i] < lowest[i + 1] for i in range(0, N_HITS, 2))
    assert sum(f.bit_count() == 2 for _, f, _ in notes) == int(0.1 * N_HITS)


def test_gaps_become_sustains():
    freqs = [440] * N_HITS
    wave = _tones(freqs)
    wave[:, int(BEATS[9] * SR) : int(BEATS[12] * SR)] = 0
    notes = build_charter('onset').chart(wave, BEATS, 'medium')
    by_beat = {b: s for b, _, s in notes}
    assert 9 not in by_beat and by_beat[8] == pytest.approx(3.5)


def test_silence_gives_no_notes():
    assert build_charter('onset').chart(torch.zeros(1, SR * 11), BEATS, 'hard') == []


def test_model_charter_charts_every_window(tmp_path):
    write_training_data(tmp_path / 'data')
    tiny = {'d_model': 32, 'n_heads': 2, 'encoder_layers': 1, 'decoder_layers': 1, 'ff_dim': 64}
    checkpoint = train(
        tmp_path / 'data',
        tmp_path / 'run',
        ModelConfig(window_beats=8, **tiny),
        TrainConfig(epochs=1, batch_size=4, num_workers=0, device='cpu'),
    )
    charter = build_charter('model', checkpoint=checkpoint, device='cpu')
    notes = charter.chart(_tones([440] * N_HITS), BEATS, 'medium')
    assert all(0 <= b < len(BEATS) and 1 <= f <= 63 and s >= 0 for b, f, s in notes)
    assert notes == sorted(notes)
