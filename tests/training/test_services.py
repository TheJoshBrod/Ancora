import json
import math

import pytest
import torch
from test_factories import write_training_data, write_training_song

from ancora.data.tokenizer.constants import FRETS_OFFSET
from ancora.model.schemas import ModelConfig
from ancora.model.services import load_model
from ancora.training.schemas import TrainConfig
from ancora.training.services import WindowDataset, collate, train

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


def test_lane_shift_moves_the_whole_window(tmp_path):
    write_training_song(tmp_path, 's', frets=(2,))
    torch.manual_seed(0)
    data = WindowDataset(tmp_path, ['s'], 'mel', 4, train=True, lane_shift_p=1.0)
    shifted = [_frets(data[i]['tokens'].numpy()) for i in range(len(data))]
    assert all(f in (set(), {1}, {4}) for f in shifted)
    assert {1} in shifted and {4} in shifted


@pytest.mark.parametrize('features', ['mel', 'encodec'])
def test_train_writes_checkpoints_and_metrics(tmp_path, features):
    write_training_data(tmp_path / 'data')
    out = tmp_path / 'run'
    best = train(
        tmp_path / 'data',
        out,
        ModelConfig(features=features, window_beats=4, **TINY),
        TrainConfig(epochs=2, batch_size=4, warmup_steps=2, num_workers=0, device='cpu'),
    )
    lines = [json.loads(line) for line in (out / 'metrics.jsonl').read_text().splitlines()]
    assert [m['epoch'] for m in lines] == [1, 2]
    assert all(math.isfinite(m['train_loss']) and math.isfinite(m['val_loss']) for m in lines)
    assert (out / 'last.pt').exists() and best == out / 'best.pt'
    assert load_model(best).config.features == features
