import numpy as np
import pytest
from test_factories import write_chart

from ancora.data.chart.services import load_chart
from ancora.eval.services import (
    beat_pattern_match,
    evaluate,
    match_onsets,
    oracle,
    paired_compare,
    repetition,
    rhythm_divergence,
    score_chart,
    subdivision_labels,
    summarize,
)

G, R, Y, B, OPEN = 1, 2, 4, 8, 32


def _chart(times, frets, sustains=None):
    sustains = sustains or [0.0] * len(times)
    return [(float(t), f, s) for t, f, s in zip(times, frets, sustains, strict=True)]


def test_match_onsets_prefers_closest_pairs():
    assert match_onsets([1.0, 1.15], [1.08, 1.12]) == [(0, 0), (1, 1)]
    assert match_onsets([1.0], [1.05, 0.97]) == [(0, 1)]
    assert match_onsets([1.0], [1.2]) == []
    assert match_onsets([], [1.0]) == [] and match_onsets([1.0], []) == []


def test_match_onsets_keeps_the_most_pairs():
    assert match_onsets([1.00, 1.10], [1.09, 1.15]) == [(0, 0), (1, 1)]
    ref = np.arange(16) * 0.075 + 1.0
    pred = ref + np.random.default_rng(0).uniform(-0.09, 0.09, 16)
    assert len(match_onsets(ref, pred)) == 16


def test_evaluate_uses_one_offset_per_song(tmp_path):
    write_chart(tmp_path / 'song')
    chart = load_chart(tmp_path / 'song')
    assert chart is not None
    exact = oracle({'s': chart})
    shift = {'medium': 0.03, 'expert': -0.03}

    def predict(song_id, d, beats):
        return [(t + shift[d], f, s) for t, f, s in exact(song_id, d, beats)]

    rows = evaluate([('s', chart, chart.beat_times())], predict, tol=0.01, step=0.01)
    by_diff = {r['difficulty']: r for r in rows}
    assert [r['offset_s'] for r in rows] == pytest.approx([-0.03, -0.03])
    assert by_diff['medium']['f1'] == 1 and by_diff['expert']['f1'] == 0


def test_identical_charts_score_perfectly():
    ref = _chart([1, 1.5, 2, 2.5], [G, R, Y | B, OPEN])
    s = score_chart(ref, ref)
    assert s['f1'] == 1 and s['lane_accuracy'] == 1 and s['contour_accuracy'] == 1
    assert s['offset_s'] == 0 and s['count_ratio'] == 1


def test_constant_offset_is_found():
    ref = _chart(np.arange(20) * 0.25 + 1, [G] * 20)
    s = score_chart(ref, _chart(np.arange(20) * 0.25 + 1.13, [G] * 20))
    assert s['f1'] == 1 and s['offset_s'] == pytest.approx(-0.13)


def test_missing_extra_and_wrong_lanes():
    ref = _chart([1, 2, 3, 4], [G, R, Y, B])
    pred = _chart([1.02, 2.0, 3.0, 5.0, 6.0], [G, Y, Y, B, B])
    s = score_chart(ref, pred, max_offset=0)
    assert s['precision'] == pytest.approx(3 / 5) and s['recall'] == pytest.approx(3 / 4)
    assert s['f1'] == pytest.approx(2 / 3)
    assert s['lane_accuracy'] == pytest.approx(2 / 3)
    assert s['count_ratio'] == pytest.approx(5 / 4)


def test_contour_rewards_same_motion_on_other_lanes():
    ref = _chart([1, 2, 3, 4], [G, R, Y, R])
    shifted = _chart([1, 2, 3, 4], [R, Y, B, Y])
    s = score_chart(ref, shifted)
    assert s['lane_accuracy'] == 0 and s['contour_accuracy'] == 1
    flat = score_chart(ref, _chart([1, 2, 3, 4], [G, G, G, G]))
    assert flat['contour_accuracy'] == 0


def test_empty_prediction():
    s = score_chart(_chart([1, 2], [G, R]), [])
    assert s['f1'] == 0 and s['recall'] == 0 and s['count_ratio'] == 0


def test_tight_tolerances_and_no_offset():
    ref = _chart(np.arange(10) + 1.0, [G] * 10)
    jitter = _chart(np.arange(10) + 1.0 + np.tile([0.03, -0.03], 5), [G] * 10)
    s = score_chart(ref, jitter)
    assert s['f1'] == 1 and s['f1_50ms'] == 1 and s['f1_20ms'] == 0
    late = score_chart(ref, _chart(np.arange(10) + 1.13, [G] * 10))
    assert late['f1'] == 1 and late['f1_20ms'] == 1 and late['f1_no_offset'] == 0


def test_chord_and_sustain_accuracy():
    ref = _chart([1, 2, 3], [G, G | R, G | R | Y], [0.0, 0.5, 1.0])
    pred = _chart([1, 2, 3], [R, Y | B, G | R], [0.05, 0.55, 0.5])
    s = score_chart(ref, pred)
    assert s['chord_accuracy'] == pytest.approx(2 / 3)
    assert s['sustain_accuracy'] == pytest.approx(2 / 3)


def test_summarize_reports_per_difficulty_and_pooled():
    rows = [
        {
            'song_id': 'a',
            'difficulty': 'expert',
            **score_chart(_chart([1, 2], [G, R]), _chart([1, 2], [G, R])),
        },
        {'song_id': 'b', 'difficulty': 'expert', **score_chart(_chart([1, 2, 3, 4], [G] * 4), [])},
        {'song_id': 'a', 'difficulty': 'easy', **score_chart(_chart([1], [G]), _chart([1], [G]))},
    ]
    s = summarize(rows)
    assert s['expert']['n_charts'] == 2 and s['expert']['f1'] == pytest.approx(0.5)
    assert s['expert']['f1_pooled'] == pytest.approx(2 * 2 / (6 + 2))
    assert s['easy']['f1'] == 1 and s['all']['n_charts'] == 3


def test_paired_compare_averages_songs_first():
    a = [{'song_id': s, 'difficulty': d, 'f1': 0.5} for s in 'abcdef' for d in ('easy', 'expert')]
    b = [{**r, 'f1': 0.6} for r in a]
    c = paired_compare(a, b)
    assert c['n_songs'] == 6 and c['better'] == 6 and c['p_value'] < 0.05
    assert c['mean_delta'] == pytest.approx(0.1)
    same = paired_compare(a, a)
    assert same['tie'] == 6 and same['p_value'] == 1


def test_oracle_on_chart_and_shifted_beats(tmp_path):
    write_chart(tmp_path / 'song')
    chart = load_chart(tmp_path / 'song')
    assert chart is not None
    beats = chart.beat_times()
    for grid in (beats, beats + 0.004):
        rows = evaluate([('s', chart, grid)], oracle({'s': chart}), max_offset=0)
        by_diff = {r['difficulty']: r for r in rows}
        assert by_diff.keys() == {'medium', 'expert'}
        assert all(r['f1_20ms'] == 1 and r['lane_accuracy'] == 1 for r in rows)
        # the medium blue sustain runs under the next note, and tokens end it there
        assert by_diff['medium']['sustain_accuracy'] == pytest.approx(4 / 5)
        assert by_diff['expert']['sustain_accuracy'] == 1


def test_subdivision_labels():
    beats = np.arange(8) * 0.5 + 1.0
    positions = np.array([0, 1.5, 2 + 1 / 3, 3.25, 4 + 1 / 6, 5.125, 6.1])
    labels = subdivision_labels(np.interp(positions, np.arange(8), beats), beats)
    assert labels == ['4th', '8th', '12th', '16th', '24th', '32nd', 'other']


def test_recall_by_subdivision_uses_reference_labels():
    beats = np.arange(40) * 0.5 + 1.0
    positions = np.array([b + f for b in range(0, 36, 3) for f in (0, 0.5, 1 / 3)])
    times = np.interp(positions, np.arange(40), beats)
    ref = _chart(times, [G] * len(times))
    kept = times[np.mod(positions, 1).round(3) != 0.333]
    pred = _chart(kept + np.tile([0.012, -0.012], 12), [G] * 24)
    rows = [{'song_id': 'a', 'difficulty': 'expert', **score_chart(ref, pred, beats=beats)}]
    by = summarize(rows)['expert']['recall_by_subdivision']
    assert by['4th'] == {'recall': 1, 'n_ref': 12} and by['8th'] == {'recall': 1, 'n_ref': 12}
    assert by['12th'] == {'recall': 0, 'n_ref': 12}


BEATS = np.arange(0, 16) * 0.5


def _on_beats(positions, frets):
    return _chart(np.interp(positions, np.arange(len(BEATS)), BEATS), frets)


def test_a_metronome_scores_no_better_than_the_grid():
    syncopated = [p + o for p in range(0, 14, 2) for o in (0, 0.75, 1.5)]
    ref = _on_beats(syncopated, [G, R, Y] * 7)
    eighths = np.arange(0, 15, 0.5)
    metronome = score_chart(ref, _on_beats(eighths, [G] * len(eighths)), beats=BEATS)
    exact = score_chart(ref, ref, beats=BEATS)
    assert metronome['f1_over_grid'] <= 1e-9
    assert metronome['repeat_rate'] == 1 and metronome['longest_run'] == len(eighths)
    assert (
        exact['f1_over_grid'] == pytest.approx(1 - exact['grid_f1']) and exact['f1_over_grid'] > 0
    )
    assert exact['beat_pattern'] == 1 and exact['rhythm_divergence'] == 0


def test_beat_pattern_counts_each_beat_once():
    assert beat_pattern_match([0, 0.5, 1, 1.5], [0, 1]) == pytest.approx(0.5)
    assert beat_pattern_match([0, 1], [0.25, 1]) == pytest.approx(0.5)


def test_rhythm_divergence_compares_gap_mix():
    eighths, quarters = np.arange(0, 8, 0.5), np.arange(0, 8, 1.0)
    assert rhythm_divergence(eighths, eighths) == 0
    assert rhythm_divergence(eighths, quarters) == pytest.approx(1)


def test_repetition_rate_and_longest_run():
    assert repetition([G, G, G, R, R]) == (0.75, 3)
    assert repetition([G]) == (0.0, 1)
