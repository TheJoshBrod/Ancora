# Training

Trains the chart model on the output of [preprocessing](preprocessing.md).

## Usage

```bash
uv run scripts/preprocess.py --source "$SONGS" --features encodec mel
uv run scripts/split.py --data data
uv run scripts/train.py --data data --out outputs/run1 --features mel
```

- `--features`: `mel` (beat-synchronous log-mel, `mel_beat48.npy`) or `encodec`
  (EnCodec codes, `audio_codes.npy`). Songs without that feature file are skipped.
- `--window-beats` (default 32): beats per training example. Long songs are charted
  window by window.
- `--d-model`, `--layers`: model size (default 256 and 4 encoder + 4 decoder layers, about
  9.5M parameters).
- `--epochs`, `--batch-size`, `--lr`, `--grad-accum`, `--lane-shift-p`, `--workers`,
  `--seed`, `--device`.

Training uses the `train` and `val` song lists in `dataset_split.json`.

## Outputs

Under `--out`:

```
config.json     model and training settings
metrics.jsonl   one line per epoch: train token/sustain loss, val loss, learning rate
last.pt         checkpoint after the latest epoch
best.pt         checkpoint with the lowest val loss
```

## Model

![Ancora chart model architecture](model.svg)

- **Encoder:** the audio for one window. Mel frames are grouped 4 at a time (12 per beat)
  and projected; EnCodec's 8 codebooks are embedded and summed per frame (75 per second).
- **Decoder:** the window's tokens (`BOS BEAT [POS_k FRETS_m]* ... EOS`), with a difficulty
  embedding added to every token.
- **Loss:** cross-entropy on the next token (`PAD` ignored) plus cross-entropy on the
  sustain class at each `FRETS` token.
- **Augmentation:** with probability `--lane-shift-p`, a training window's frets move one
  lane up or down when every note stays in range (Easy within G-Y, Medium within G-B).
- **Generation:** greedy, constrained to valid sequences: `FRETS` only after `POS`,
  positions rising within a beat, and exactly the window's number of beats.

## Using a checkpoint

```python
from ancora.charter.services import build_charter

charter = build_charter('model', checkpoint='outputs/run1/best.pt')
notes = charter.chart(waveform, beat_times_s, 'medium')
```

`notes` is `[(beat, frets, sustain_beats)]`, ready for the `.chart` exporter.

## Known limitations

- Beats come from the chart's tempo map; there is no beat tracker yet.
- Model selection uses validation loss, not F1 on generated charts.
- Separate guitar-stem features (`*_guitar.npy`) are not used.
