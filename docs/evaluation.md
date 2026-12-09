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
- `--fret-temperature` (default 0.8): how the model picks frets. Timing is always the most
  likely choice; frets are sampled at this temperature from the most likely ones covering
  90% of the probability. 0 always picks the most likely fret.
- `--beats` (default `chart`): beats the charter gets. `chart` is the chart's own tempo map;
  `tracker` is Beat This! beats, read from `data/tokens/<song_id>/beats_tracker.npz` when
  saved and tracked from the audio otherwise. Scoring is in seconds either way, against the
  chart's own notes.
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
| count | predicted notes / reference notes |
| offset | mean per-song time offset found by the search (±200 ms) |
