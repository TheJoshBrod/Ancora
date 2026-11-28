from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch

# (beat, frets, sustain_beats), the shape detokenize returns and export_chart takes
ChartNotes = list[tuple[float, int, float]]


class Charter(Protocol):
    name: str

    def chart(
        self, waveform: torch.Tensor, beat_times_s: np.ndarray, difficulty: str
    ) -> ChartNotes: ...


@dataclass(frozen=True)
class OnsetStyle:
    step_beats: float
    notes_per_min: float
    n_lanes: int
    chord_fraction: float
