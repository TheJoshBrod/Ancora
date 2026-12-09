import numpy as np
import torch
from beat_this.inference import Audio2Beats

from ancora.data.audio.constants import SR
from ancora.data.beats.constants import BEAT_THIS_CHECKPOINT, EDGE_BEATS


class BeatThisTracker:
    name = 'beat_this'

    def __init__(self, device=''):
        device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = Audio2Beats(checkpoint_path=BEAT_THIS_CHECKPOINT, device=device, dbn=False)

    def track(self, waveform: torch.Tensor):
        beats, downbeats = self.model(waveform.squeeze(0).numpy(), SR)
        return np.asarray(beats, dtype=np.float64), np.asarray(downbeats, dtype=np.float64)


def extend_beats(beats, duration_s):
    beats = np.unique(np.asarray(beats, dtype=np.float64))
    if len(beats) < 2:
        raise ValueError('Need at least 2 tracked beats')
    head = np.median(np.diff(beats[:EDGE_BEATS]))
    tail = np.median(np.diff(beats[-EDGE_BEATS:]))
    n_head = int(np.floor(beats[0] / head))
    n_tail = int(np.ceil(max(0.0, duration_s - beats[-1]) / tail))
    before = beats[0] - head * np.arange(n_head, 0, -1)
    after = beats[-1] + tail * np.arange(1, n_tail + 1)
    return np.concatenate([before, beats, after])


def beat_positions(times_s, beats):
    times = np.asarray(times_s, dtype=np.float64)
    idx = np.arange(len(beats), dtype=np.float64)
    pos = np.interp(times, beats, idx)
    first = (times - beats[0]) / (beats[1] - beats[0])
    last = len(beats) - 1 + (times - beats[-1]) / (beats[-1] - beats[-2])
    return np.where(times < beats[0], first, np.where(times > beats[-1], last, pos))
