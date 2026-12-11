# Evaluation

Charts held-out songs with a charter and scores each difficulty against the song's own chart.

## Usage

```bash
uv run scripts/evaluate.py --charter onset --out outputs/eval/onset
uv run scripts/evaluate.py --charter model --checkpoint outputs/run1/best.pt \
    --out outputs/eval/run1 --baseline outputs/eval/onset/rows.jsonl
```

- `--charter`: `onset` (the placeholder baseline) or `model` (needs `--checkpoint`).
- `--split` (default `test`): which song list in `dataset_split.json` to chart.
- `--data` (default `data`): needs `manifest.csv` and `dataset_split.json`. Charts and audio
  are read from each song's source folder (or `data/extracted/` for `.sng` songs), so the
  song library must still be where preprocessing found it.
- `--baseline`: another run's `rows.jsonl`. Prints a paired per-song comparison of F1, lane
  and contour accuracy with a sign-flip permutation p-value.
- `--fret-temperature` (default 0.8): how the model picks frets. Frets are sampled at this
  temperature from the most likely ones covering 90% of the probability. 0 always picks the
  most likely fret.
- `--timing-temperature` (default 0): the same for note timing (the next note's position or
  the next beat). 0 always picks the most likely, which tends to write an even grid.
- `--beats` (default `chart`): beats the charter gets. `chart` is the chart's own tempo map;
  `tracker` is Beat This! beats, read from `data/tokens/<song_id>/beats_tracker.npz` when
  saved and tracked from the audio otherwise. Scoring is in seconds either way, against the
  chart's own notes. `tracker16` is the same beats for a model trained with `--beats tracker16`.
- `--note-bias` (default 0): subtracted from the model's note-position logits, so a note needs
  more confidence to be written. One value, or four for easy medium hard expert. `0.5 0 0.8 0.7`
  brings every difficulty to within 10% of the real note count but costs 0.025 test F1: it
  drops real notes about as often as extra ones.
- `--limit`, `--device`.

Progress is logged every 5 songs.

## Outputs

Under `--out`:

```
rows.jsonl    one line per (song, difficulty) with every metric
summary.json  means per difficulty and overall, pooled F1, recall by subdivision
```

The printed table:

| Column | Meaning |
| --- | --- |
| F1 | mean per-chart onset F1 within ±100 ms, after one time offset per song |
| F1 pool | F1 over all notes of all charts together |
| F1@50ms | same as F1 with a ±50 ms window |
| prec, recall | onset precision and recall |
| lane | exact fret match on matched notes |
| contour | whether each step between matched notes goes up, down or stays on the same lowest lane, as in the chart |
| count | predicted notes / reference notes, mean over charts. A few charts with 1-3 notes give ratios in the hundreds, so this is far above the pooled ratio (total predicted / total reference notes) |
| offset | mean per-song time offset found by the search (±200 ms) |

A second table compares each chart against a metronome. A steady note on every 8th already scores
F1 of about 0.70 on Hard and Expert, so plain F1 can't tell a model from a grid. These columns can.
Predicted charts are aligned to the reference with a ±25 ms window here, instead of ±100 ms, so a
grid can't lock on half a beat out of phase.

| Column | Meaning |
| --- | --- |
| grid F1 | F1 of the best metronome (a note every beat, 8th or 16th) on the reference chart's own beats |
| F1 tight | F1 within ±100 ms after the ±25 ms alignment |
| vs grid | F1 tight minus grid F1. 0 is no better than a metronome; this picks `best.pt` in training |
| pattern | per beat, the overlap of predicted and reference note positions at 1/12-beat resolution, averaged over beats where either has a note |
| rhythm | Jensen-Shannon divergence (0-1) between the predicted and reference mix of gaps between notes; 0 is the same mix |
| repeat, rep ref | share of notes with the same frets as the previous note, predicted and reference |
| run, run ref | longest run of notes on the same frets, predicted and reference |

`--baseline` also compares `vs grid` and `pattern`, when both runs have them.
