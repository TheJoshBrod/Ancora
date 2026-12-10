from dataclasses import dataclass


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 50
    batch_size: int = 16
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 500
    grad_accum: int = 1
    grad_clip: float = 1.0
    sustain_weight: float = 1.0
    lane_shift_p: float = 0.3
    spec_augment: bool = False
    fret_dropout: float = 0.5
    beats: str = 'chart'
    beat_weight: tuple[float, ...] = (1.0,)
    eval_every: int = 0
    patience: int = 3
    val_f1_songs: int = 50
    num_workers: int = 2
    seed: int = 0
    device: str = ''
