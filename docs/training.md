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
  (`tracker`, which needs [tracker beats](preprocessing.md#tracker-beats), or `tracker16`,
  the same with notes snapped to the nearest 16th). Keep `chart`; see [Beat grid](#beat-grid).
- `--beat-weight` (default 1): loss weight on `BEAT` and `EOS` targets, the choice to write
  no more notes in a beat. One value, or four for easy medium hard expert. Above 1, extra
  notes cost more. `2 1 2 1` made Easy write half the real notes and cost 0.075 test F1, so
  keep 1.
- `--time-embed`: add each chart token's musical time (beat x 48 + position) to the decoder
  input, on the same scale as the audio positions, so the decoder knows where in the audio it
  is. Mel only.
- `--beat-bias`: subtract from each decoder head's attention to the audio a penalty that grows
  with the beats between the chart token and the audio, at 1, 1/2, 1/4 ... per beat, with
  the last head unbiased (like CloneCharter's beat-distance bias, or ALiBi). Mel only.
- `--eval-every` (default 0): validate every N optimizer steps instead of once per epoch.
  Each check also logs `val_audio_gap` (`audio gap` in the log line): how much the val loss rises
  when every window gets another window's audio, scored on the same shuffled batches so only the
  audio differs. Near zero means the decoder ignores the audio; it should grow as the model learns
  to listen (audio2chart, arXiv:2511.03337, App. C). It costs two more passes over the val windows.
  The check with the largest gap is also saved as `best_gap.pt`.
  Every second check also logs the loss on the test split (`test_loss` in `metrics.jsonl`) to
  watch that val and test agree. It is never used to pick `best.pt` or to stop.
- `--patience` (default 3): stop after this many validation checks without improvement.
  0 never stops early.
- `--val-f1-songs` (default 50): at each check, chart this many val songs from their saved
  features and score them against their tokenized charts. `best.pt` is chosen by F1 minus
  the best metronome's F1 (`vs grid` in [evaluation](evaluation.md#outputs)), since plain F1
  rewards a note on every 8th; with 0 it is chosen by val loss.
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

## Beat grid

Train on chart beats and chart on tracker beats. On the 461 test songs (frets at T=0.8):

| trained on / charted on | F1 | note count |
|---|---|---|
| chart / chart | 0.686 | 2.17 |
| chart / tracker | 0.661 | 2.14 |
| tracker / tracker | 0.434 | 0.77 |
| tracker16 / tracker | 0.657 | 2.05 |

The tracker grid itself loses no timing: reference charts re-tokenized on it score F1 0.997
or better. But tracker beats jitter by ~10 ms, so notes land 1-3 positions off musical
subdivisions (23% of Expert notes on a 16th position, against 89% on chart beats). The
model's probability for one note is split across neighbouring positions, so it under-charts.

Snapping training notes to the nearest 16th of the tracker grid (`tracker16`) fixes the
under-charting but is still 0.004 F1 below training on chart beats (p=0.004), and Expert
writes 1.30x the real notes pooled over songs, against 1.04x. Snapping merges 9.6% of Expert
notes (16th-note triplets and 32nds).

## Known limitations

- Model selection uses validation loss, not F1 on generated charts.
- Separate guitar-stem features (`*_guitar.npy`) are not used.
