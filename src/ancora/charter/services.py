from collections.abc import Callable

import numpy as np
import torch
import torchaudio

from ancora.charter.constants import (
    FRET_TEMPERATURE,
    HOP_S,
    LANE_CONTEXT_NOTES,
    MIN_STRENGTH_RATIO,
    MIN_SUSTAIN_GAP_BEATS,
    N_MELS,
    ONSET_STYLES,
    PEAK_WINDOW_S,
    SUSTAIN_RELEASE_BEATS,
)
from ancora.charter.schemas import Charter, ChartNotes
from ancora.data.audio.constants import SR
from ancora.data.audio.services import ENCODERS
from ancora.data.tokenizer.constants import SUSTAIN_CLASSES
from ancora.data.tokenizer.services import subdivision_times, times_from_beat_positions
from ancora.model.services import chart_song, load_model


class OnsetCharter:
    name = 'onset'

    def __init__(self):
        self.hop = round(SR * HOP_S)
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SR, n_fft=2048, hop_length=self.hop, n_mels=N_MELS
        )

    @torch.no_grad()
    def _features(self, waveform):
        logmel = torch.log(self.mel(waveform).squeeze(0) + 1e-5).numpy()
        flux = np.maximum(np.diff(logmel, axis=1, prepend=logmel[:, :1]), 0).sum(axis=0)
        level = logmel - logmel.min(axis=0)
        centroid = (np.arange(N_MELS)[:, None] * level).sum(axis=0) / (level.sum(axis=0) + 1e-8)
        return flux, centroid

    def chart(self, waveform, beat_times_s, difficulty) -> ChartNotes:
        style = ONSET_STYLES[difficulty]
        beats = np.asarray(beat_times_s, dtype=np.float64)
        flux, centroid = self._features(waveform)

        slots = np.arange(0, len(beats) - 1, style.step_beats)
        frames = np.clip(np.round(times_from_beat_positions(slots, beats) / HOP_S), 0, None)
        frames = np.minimum(frames.astype(int), len(flux) - 1)
        w = max(1, round(PEAK_WINDOW_S / HOP_S))
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(flux, w), 2 * w + 1)
        strength = windows[frames].max(axis=1)

        n_keep = int(style.notes_per_min * (beats[-1] - beats[0]) / 60)
        top = np.argsort(-strength, kind='stable')[:n_keep]
        keep = np.sort(top[strength[top] > MIN_STRENGTH_RATIO * strength.max()])
        if not len(keep):
            return []

        pitch = centroid[frames[keep]]
        lanes = np.array(
            [
                np.mean(pitch[max(0, i - LANE_CONTEXT_NOTES) : i + LANE_CONTEXT_NOTES + 1] < p)
                for i, p in enumerate(pitch)
            ]
        )
        lanes = np.round(lanes * (style.n_lanes - 1) / max(lanes.max(), 1e-8)).astype(int)
        frets = 1 << lanes
        n_chords = int(style.chord_fraction * len(keep))
        if n_chords:
            loud = np.argsort(-strength[keep], kind='stable')[:n_chords]
            partner = np.where(lanes[loud] + 1 < style.n_lanes, lanes[loud] + 1, lanes[loud] - 1)
            frets[loud] |= 1 << partner

        positions = slots[keep]
        gaps = np.append(np.diff(positions), 0.0)
        sustains = np.where(gaps >= MIN_SUSTAIN_GAP_BEATS, gaps - SUSTAIN_RELEASE_BEATS, 0.0)
        sustains = np.minimum(sustains, SUSTAIN_CLASSES[-1])
        return [
            (float(p), int(f), float(s)) for p, f, s in zip(positions, frets, sustains, strict=True)
        ]


class ModelCharter:
    name = 'model'

    def __init__(self, checkpoint, device='', fret_temperature=FRET_TEMPERATURE):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = load_model(checkpoint, self.device)
        self.encoder = ENCODERS[self.model.config.features](self.device)
        self.fret_temperature = fret_temperature

    def chart(self, waveform, beat_times_s, difficulty) -> ChartNotes:
        beats = np.asarray(beat_times_s, dtype=np.float64)
        features = self.encoder.encode(waveform, subdivision_times(beats))
        return chart_song(
            self.model, features, beats, difficulty, self.device, self.fret_temperature
        )


CHARTERS: dict[str, Callable[..., Charter]] = {
    OnsetCharter.name: OnsetCharter,
    ModelCharter.name: ModelCharter,
}


def build_charter(name, **kwargs) -> Charter:
    return CHARTERS[name](**kwargs)
