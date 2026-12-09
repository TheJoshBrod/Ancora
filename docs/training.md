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
  7.5M parameters with mel and 9.5M with EnCodec).
- `--dropout` (default 0.1), `--weight-decay` (default 0.01): regularization.
- `--spec-augment`: while training, mask up to 2 spans of 1 beat and 2 bands of 8 mel bins
  in each window, and change its gain by up to ±6 dB. Mel only.
- `--fret-dropout` (default 0.5): while training, swap each earlier fret token the decoder sees
  for a random fret from the same window with this chance. Targets are unchanged, so the
  decoder has to take lanes from the audio instead of continuing the chart's pattern.
  0 turns it off.
- `--beats` (default `chart`): train on the chart's own tempo map or on tracker beats
  (`tracker`, which needs [tracker beats](preprocessing.md#tracker-beats)). Tracker beats
  are what the model gets at inference.
- `--eval-every` (default 0): validate every N optimizer steps instead of once per epoch.
- `--patience` (default 3): stop after this many validation checks without improvement.
  0 never stops early.
- `--val-f1-songs` (default 50): at each check, chart this many val songs from their saved
  features and score them against their tokenized charts. `best.pt` is chosen by this F1;
  with 0 it is chosen by val loss.
- `--epochs`, `--batch-size`, `--lr`, `--grad-accum`, `--lane-shift-p`, `--workers`,
  `--seed`, `--device`.

Training uses the `train` and `val` song lists in `dataset_split.json`. The optimizer is
AdamW with linear warmup and cosine decay over `--epochs`, so with early stopping, set
`--epochs` near the expected stopping point or the learning rate barely decays.

## Outputs

Under `--out`:

```
config.json     model and training settings
metrics.jsonl   one line per check: epoch, step, train token/sustain loss, val loss,
                val F1, lane and contour accuracy, learning rate
last.pt         checkpoint at the latest check
best.pt         checkpoint with the best val F1 (or lowest val loss)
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
- **Generation:** constrained to valid sequences: `FRETS` only after `POS`, positions rising
  within a beat, exactly the window's number of beats, and no lanes past the difficulty's
  highest (Easy up to yellow, Medium up to blue). Timing tokens are greedy. Frets
  are greedy during training checks; the model charter samples them at temperature 0.8
  from the most likely frets covering 90% of the probability, since greedy frets pile onto
  one lane.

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
