import itertools
import math

import numpy as np

from ancora.data.preprocess import sustain_cutoff_beats
from ancora.data.tokenizer.constants import SUBDIV
from ancora.data.tokenizer.services import detokenize, times_from_beat_positions, tokenize

ONSET_TOLERANCE_S = 0.1
TIGHT_TOLERANCES_S = (0.02, 0.05)
MAX_OFFSET_S = 0.2
OFFSET_STEP_S = 0.005
ALIGN_TOLERANCE_S = 0.025
GRID_STEPS_BEATS = (1.0, 0.5, 0.25)
PATTERN_SLOTS = 12
MAX_GAP_BEATS = 4
SUMMARY_KEYS = (
    'f1',
    'f1_20ms',
    'f1_50ms',
    'f1_no_offset',
    'precision',
    'recall',
    'lane_accuracy',
    'contour_accuracy',
    'chord_accuracy',
    'sustain_accuracy',
    'count_ratio',
    'offset_s',
    'f1_aligned',
    'grid_f1',
    'f1_over_grid',
    'beat_pattern',
    'rhythm_divergence',
    'repeat_rate',
    'repeat_rate_ref',
    'longest_run',
    'longest_run_ref',
)
SUBDIVISIONS = {1: '4th', 2: '8th', 3: '12th', 4: '16th', 6: '24th', 8: '32nd'}


def _score_at(row_lo, row, j):
    return row[min(j - row_lo, len(row) - 1)][0]


def match_onsets(ref_times, pred_times, tol=ONSET_TOLERANCE_S):
    ref, pred = np.asarray(ref_times, dtype=np.float64), np.asarray(pred_times, dtype=np.float64)
    if not len(ref):
        return []
    ref_order, pred_order = np.argsort(ref, kind='stable'), np.argsort(pred, kind='stable')
    r_s, p_s = ref[ref_order], pred[pred_order]
    lo = np.searchsorted(p_s, r_s - tol, side='left')
    hi = np.searchsorted(p_s, r_s + tol, side='right')

    rows = []
    prev_lo, prev = 0, [((0, 0.0), 'skip_ref')]
    for i in range(len(r_s)):
        row = [(_score_at(prev_lo, prev, lo[i]), 'skip_ref')]
        for j in range(lo[i] + 1, hi[i] + 1):
            n, err = _score_at(prev_lo, prev, j - 1)
            row.append(
                max(
                    (_score_at(prev_lo, prev, j), 'skip_ref'),
                    (row[-1][0], 'skip_pred'),
                    ((n + 1, err - abs(r_s[i] - p_s[j - 1])), 'match'),
                    key=lambda c: c[0],
                )
            )
        rows.append((int(lo[i]), row))
        prev_lo, prev = int(lo[i]), row

    matches, j = [], int(hi[-1])
    for i in reversed(range(len(r_s))):
        row_lo, row = rows[i]
        j = min(j, row_lo + len(row) - 1)
        while row[j - row_lo][1] == 'skip_pred':
            j -= 1
        if row[j - row_lo][1] == 'match':
            matches.append((int(ref_order[i]), int(pred_order[j - 1])))
            j -= 1
    return sorted(matches)


def _anchor_lane(frets):
    lanes = frets & 0b11111
    return (lanes & -lanes).bit_length() - 1 if lanes else -1


def _f1(n_match, n_ref, n_pred):
    return 2 * n_match / (n_ref + n_pred) if n_ref + n_pred else 0.0


def _mean(values):
    return float(np.mean(values)) if len(values) else 0.0


def subdivision_labels(times_s, beat_times_s):
    steps = np.round(np.mod(_beat_positions(times_s, beat_times_s), 1) * SUBDIV).astype(int)
    return [SUBDIVISIONS.get(SUBDIV // math.gcd(int(k) % SUBDIV, SUBDIV), 'other') for k in steps]


def _subdivision_counts(ref_t, matches, beats):
    labels = np.array(subdivision_labels(ref_t, beats))
    hit = np.zeros(len(ref_t), dtype=bool)
    hit[[r for r, _ in matches]] = True
    return {
        c: (int(hit[labels == c].sum()), n)
        for c in [*SUBDIVISIONS.values(), 'other']
        if (n := int((labels == c).sum()))
    }


def _times(events):
    return np.array([e[0] for e in events], dtype=np.float64)


def grid_f1(ref_t, beats, tol=ONSET_TOLERANCE_S):
    best = 0.0
    for step in GRID_STEPS_BEATS:
        grid = times_from_beat_positions(np.arange(0, len(beats) - 1, step), beats)
        best = max(best, _f1(len(match_onsets(ref_t, grid, tol)), len(ref_t), len(grid)))
    return best


def _beat_slots(positions):
    by_beat = {}
    for slot in np.round(np.asarray(positions) * PATTERN_SLOTS).astype(int):
        by_beat.setdefault(slot // PATTERN_SLOTS, set()).add(slot % PATTERN_SLOTS)
    return by_beat


def beat_pattern_match(ref_pos, pred_pos):
    ref, pred = _beat_slots(ref_pos), _beat_slots(pred_pos)
    return _mean(
        [
            len(ref.get(b, set()) & pred.get(b, set()))
            / len(ref.get(b, set()) | pred.get(b, set()))
            for b in ref.keys() | pred.keys()
        ]
    )


def _gap_histogram(positions):
    n_bins = MAX_GAP_BEATS * PATTERN_SLOTS + 1
    gaps = np.round(np.diff(np.sort(positions)) * PATTERN_SLOTS).astype(int)
    return np.bincount(np.clip(gaps, 0, n_bins - 1), minlength=n_bins).astype(np.float64)


def rhythm_divergence(ref_pos, pred_pos):
    p, q = _gap_histogram(ref_pos), _gap_histogram(pred_pos)
    if not p.sum() or not q.sum():
        return 1.0
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2

    def kl(a):
        nz = a > 0
        return float(np.sum(a[nz] * np.log2(a[nz] / m[nz])))

    return (kl(p) + kl(q)) / 2


def repetition(frets):
    if len(frets) < 2:
        return 0.0, len(frets)
    same = [a == b for a, b in itertools.pairwise(frets)]
    longest = run = 1
    for s in same:
        run = run + 1 if s else 1
        longest = max(longest, run)
    return float(np.mean(same)), longest


def _grid_scores(ref_t, pred_t, ref_f, pred_f, beats, tol):
    f1_aligned = _f1(len(match_onsets(ref_t, pred_t, tol)), len(ref_t), len(pred_t))
    grid = grid_f1(ref_t, beats, tol)
    ref_pos, pred_pos = _beat_positions(ref_t, beats), _beat_positions(pred_t, beats)
    repeat, longest = repetition(pred_f)
    repeat_ref, longest_ref = repetition(ref_f)
    return {
        'f1_aligned': f1_aligned,
        'grid_f1': grid,
        'f1_over_grid': f1_aligned - grid,
        'beat_pattern': beat_pattern_match(ref_pos, pred_pos),
        'rhythm_divergence': rhythm_divergence(ref_pos, pred_pos),
        'repeat_rate': repeat,
        'repeat_rate_ref': repeat_ref,
        'longest_run': longest,
        'longest_run_ref': longest_ref,
    }


def best_offset(charts, tol=ONSET_TOLERANCE_S, max_offset=MAX_OFFSET_S, step=OFFSET_STEP_S):
    n_steps = round(max_offset / step)
    best_key, offset = None, 0.0
    for k in range(-n_steps, n_steps + 1):
        n_found, errors = 0, []
        for ref_t, pred_t in charts:
            shifted = pred_t + k * step
            found = match_onsets(ref_t, shifted, tol)
            n_found += len(found)
            errors += [abs(ref_t[r] - shifted[p]) for r, p in found]
        key = (n_found, -np.mean(errors) if errors else 0.0, -abs(k))
        if best_key is None or key > best_key:
            best_key, offset = key, k * step
    return offset


def score_chart(
    ref,
    pred,
    tol=ONSET_TOLERANCE_S,
    max_offset=MAX_OFFSET_S,
    step=OFFSET_STEP_S,
    beats=None,
    offset=None,
    align_offset=None,
):
    ref_t, pred_t = _times(ref), _times(pred)
    ref_f, pred_f = [e[1] for e in ref], [e[1] for e in pred]
    ref_s, pred_s = [e[2] for e in ref], [e[2] for e in pred]

    if offset is None:
        offset = best_offset([(ref_t, pred_t)], tol, max_offset, step)
    matches = match_onsets(ref_t, pred_t + offset, tol)
    n_ref, n_pred, n_match = len(ref), len(pred), len(matches)

    steps = [
        (
            np.sign(_anchor_lane(ref_f[r2]) - _anchor_lane(ref_f[r1])),
            np.sign(_anchor_lane(pred_f[p2]) - _anchor_lane(pred_f[p1])),
        )
        for (r1, p1), (r2, p2) in itertools.pairwise(matches)
    ]
    tight = {
        f'f1_{round(t * 1000)}ms': _f1(len(match_onsets(ref_t, pred_t + offset, t)), n_ref, n_pred)
        for t in TIGHT_TOLERANCES_S
    }
    return {
        'f1': _f1(n_match, n_ref, n_pred),
        **tight,
        'f1_no_offset': _f1(len(match_onsets(ref_t, pred_t, tol)), n_ref, n_pred),
        'precision': n_match / n_pred if n_pred else 0.0,
        'recall': n_match / n_ref if n_ref else 0.0,
        'offset_s': offset,
        'lane_accuracy': _mean([ref_f[r] == pred_f[p] for r, p in matches]),
        'contour_accuracy': _mean([a == b for a, b in steps]),
        'chord_accuracy': _mean(
            [ref_f[r].bit_count() == pred_f[p].bit_count() for r, p in matches]
        ),
        'sustain_accuracy': _mean([abs(ref_s[r] - pred_s[p]) <= tol for r, p in matches]),
        'count_ratio': n_pred / n_ref if n_ref else 0.0,
        'n_ref': n_ref,
        'n_pred': n_pred,
        'n_match': n_match,
        'subdivisions': {} if beats is None else _subdivision_counts(ref_t, matches, beats),
        **(
            {}
            if beats is None
            else _grid_scores(
                ref_t,
                pred_t
                + (
                    best_offset([(ref_t, pred_t)], ALIGN_TOLERANCE_S, max_offset, step)
                    if align_offset is None
                    else align_offset
                ),
                ref_f,
                pred_f,
                beats,
                tol,
            )
        ),
    }


def playable_events(chart, difficulty):
    min_ticks = sustain_cutoff_beats(chart) * chart.resolution
    return [
        (t, frets, sus if n.length >= min_ticks else 0.0)
        for (t, frets, sus), n in zip(
            chart.events_seconds(difficulty), chart.notes.get(difficulty) or [], strict=True
        )
    ]


def evaluate(songs, predict, tol=ONSET_TOLERANCE_S, max_offset=MAX_OFFSET_S, step=OFFSET_STEP_S):
    rows = []
    for song_id, chart, beats in songs:
        charts = {
            d: (playable_events(chart, d), predict(song_id, d, beats))
            for d in chart.difficulties_present()
        }
        pairs = [(_times(ref), _times(pred)) for ref, pred in charts.values()]
        offset = best_offset(pairs, tol, max_offset, step)
        align_offset = best_offset(pairs, ALIGN_TOLERANCE_S, max_offset, step)
        rows += [
            {
                'song_id': song_id,
                'difficulty': d,
                **score_chart(
                    ref,
                    pred,
                    tol,
                    beats=chart.beat_times(),
                    offset=offset,
                    align_offset=align_offset,
                ),
            }
            for d, (ref, pred) in charts.items()
        ]
    return rows


def _pooled_subdivisions(rows):
    totals = {}
    for r in rows:
        for c, counts in r.get('subdivisions', {}).items():
            totals[c] = [a + b for a, b in zip(totals.get(c, (0, 0)), counts, strict=True)]
    return {
        c: {'recall': totals[c][0] / totals[c][1], 'n_ref': totals[c][1]}
        for c in [*SUBDIVISIONS.values(), 'other']
        if c in totals
    }


def summarize(rows):
    groups = {'all': rows}
    for r in rows:
        groups.setdefault(r['difficulty'], []).append(r)
    return {
        name: {
            'n_charts': len(g),
            'f1_pooled': _f1(*(sum(r[k] for r in g) for k in ('n_match', 'n_ref', 'n_pred'))),
            **{k: _mean([r[k] for r in g if k in r]) for k in SUMMARY_KEYS},
            'recall_by_subdivision': _pooled_subdivisions(g),
        }
        for name, g in groups.items()
    }


def paired_compare(rows_a, rows_b, metric='f1', n_perm=10000, seed=0):
    def per_song(rows):
        by_song = {}
        for r in rows:
            by_song.setdefault(r['song_id'], []).append(r[metric])
        return {s: np.mean(v) for s, v in by_song.items()}

    a, b = per_song(rows_a), per_song(rows_b)
    delta = np.array([b[s] - a[s] for s in sorted(a.keys() & b.keys())])
    if not len(delta):
        return {'n_songs': 0, 'mean_delta': 0.0, 'p_value': 1.0, 'better': 0, 'worse': 0, 'tie': 0}
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n_perm, len(delta)))
    null = np.abs((signs * delta).mean(axis=1))
    return {
        'n_songs': len(delta),
        'mean_delta': float(delta.mean()),
        'p_value': float((np.sum(null >= abs(delta.mean()) - 1e-12) + 1) / (n_perm + 1)),
        'better': int((delta > 0).sum()),
        'worse': int((delta < 0).sum()),
        'tie': int((delta == 0).sum()),
    }


def _beat_positions(times_s, beat_times_s):
    t = np.asarray(times_s, dtype=np.float64)
    b = np.asarray(beat_times_s, dtype=np.float64)
    p = np.interp(t, b, np.arange(len(b), dtype=np.float64))
    p = np.where(t < b[0], (t - b[0]) / (b[1] - b[0]), p)
    return np.where(t > b[-1], len(b) - 1 + (t - b[-1]) / (b[-1] - b[-2]), p)


def oracle(charts):
    def predict(song_id, difficulty, beats):
        chart = charts[song_id]
        events = chart.events_seconds(difficulty)
        start = _beat_positions([e[0] for e in events], beats)
        end = _beat_positions([e[0] + e[2] for e in events], beats)
        r = tokenize(
            start,
            end,
            [e[1] for e in events],
            n_beats=len(beats),
            sustain_cutoff=sustain_cutoff_beats(chart),
        )
        notes = detokenize(r.tokens, r.sustain)
        on = times_from_beat_positions([n[0] for n in notes], beats)
        off = times_from_beat_positions([n[0] + n[2] for n in notes], beats)
        return [(float(t), n[1], float(o - t)) for t, o, n in zip(on, off, notes, strict=True)]

    return predict
