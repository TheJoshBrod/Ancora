from dataclasses import dataclass

from ancora.model.constants import WINDOW_BEATS


@dataclass(frozen=True)
class ModelConfig:
    features: str = 'mel'
    window_beats: int = WINDOW_BEATS
    d_model: int = 256
    n_heads: int = 4
    encoder_layers: int = 4
    decoder_layers: int = 4
    ff_dim: int = 1024
    dropout: float = 0.1
    time_embed: bool = False
    beat_bias: bool = False
