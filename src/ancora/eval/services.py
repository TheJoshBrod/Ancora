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
)
SUBDIVISIONS = {1: '4th', 2: '8th', 3: '12th', 4: '16th', 6: '24th', 8: '32nd'}


def match_onsets(ref_times, pred_times, tol=ONSET_TOLERANCE_S):
    ref, pred = np.asarray(ref_times, dtype=np.float64), np.asarray(pred_times, dtype=np.float64)
    pred_order = np.argsort(pred, kind='stable')
    pred_sorted = pred[pred_order]
    lo = np.searchsorted(pred_sorted, ref - tol, side='left')
    hi = np.searchsorted(pred_sorted, ref + tol, side='right')
    pairs = sorted(
        (abs(ref[r] - pred_sorted[p]), r, int(pred_order[p]))
        for r in range(len(ref))
        for p in range(lo[r], hi[r])
    )
    used_ref, used_pred, matches = set(), set(), []
    for _, r, p in pairs:
        if r not in used_ref and p not in used_pred:
            used_ref.add(r)
            used_pred.add(p)
            matches.append((r, p))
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


def _subdivision_counts(ref_t, pred_t, beats, tol):
    ref_c = np.array(subdivision_labels(ref_t, beats))
    pred_c = np.array(subdivision_labels(pred_t, beats))
    return {
        c: (len(match_onsets(ref_t[ref_c == c], pred_t[pred_c == c], tol)), *counts)
        for c in [*SUBDIVISIONS.values(), 'other']
        if any(counts := (int((ref_c == c).sum()), int((pred_c == c).sum())))
    }


def score_chart(
    ref, pred, tol=ONSET_TOLERANCE_S, max_offset=MAX_OFFSET_S, step=OFFSET_STEP_S, beats=None
):
    ref_t = np.array([e[0] for e in ref], dtype=np.float64)
    pred_t = np.array([e[0] for e in pred], dtype=np.float64)
    ref_f, pred_f = [e[1] for e in ref], [e[1] for e in pred]
    ref_s, pred_s = [e[2] for e in ref], [e[2] for e in pred]

    n_steps = round(max_offset / step)
    best_key, offset, matches = None, 0.0, []
    for k in range(-n_steps, n_steps + 1):
        shifted = pred_t + k * step
        found = match_onsets(ref_t, shifted, tol)
        err = np.mean([abs(ref_t[r] - shifted[p]) for r, p in found]) if found else 0.0
        key = (len(found), -err, -abs(k))
        if best_key is None or key > best_key:
            best_key, offset, matches = key, k * step, found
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
        'subdivisions': {}
        if beats is None
        else _subdivision_counts(ref_t, pred_t + offset, beats, tol),
    }


def playable_events(chart, difficulty):
    min_ticks = sustain_cutoff_beats(chart) * chart.resolution
    return [
        (t, frets, sus if n.length >= min_ticks else 0.0)
        for (t, frets, sus), n in zip(
            chart.events_seconds(difficulty), chart.notes.get(difficulty) or [], strict=True
        )
    ]


def evaluate(songs, predict, **score_kw):
    return [
        {
            'song_id': song_id,
            'difficulty': d,
            **score_chart(
                playable_events(chart, d),
                predict(song_id, d, beats),
                beats=chart.beat_times(),
                **score_kw,
            ),
        }
        for song_id, chart, beats in songs
        for d in chart.difficulties_present()
    ]


def _pooled_subdivisions(rows):
    totals = {}
    for r in rows:
        for c, counts in r.get('subdivisions', {}).items():
            totals[c] = [a + b for a, b in zip(totals.get(c, (0, 0, 0)), counts, strict=True)]
    return {
        c: {'f1': _f1(*totals[c]), 'n_ref': totals[c][1]}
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
            **{k: _mean([r[k] for r in g]) for k in SUMMARY_KEYS},
            'f1_by_subdivision': _pooled_subdivisions(g),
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
