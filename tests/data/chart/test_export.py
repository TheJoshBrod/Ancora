import numpy as np
from test_factories import write_chart

from ancora.data.chart.constants import OPEN_BIT
from ancora.data.chart.services import (
    export_chart,
    export_song_ini,
    load_chart,
    parse_chart,
    parse_ini,
)
from ancora.data.tokenizer.services import detokenize, times_from_beat_positions, tokenize


def _through_tokens(chart):
    out = {}
    for d in chart.difficulties_present():
        ticks = np.array([n.tick for n in chart.notes[d]])
        ends = ticks + np.array([n.length for n in chart.notes[d]])
        frets = [n.frets for n in chart.notes[d]]
        res = tokenize(ticks / chart.resolution, ends / chart.resolution, frets)
        out[d] = detokenize(res.tokens, res.sustain)
    return out


def test_export_matches_source_chart(tmp_path):
    write_chart(tmp_path / 'song', ini_delay=100)
    src = load_chart(tmp_path / 'song')
    beats = src.beat_times()
    notes = _through_tokens(src)
    export_chart(tmp_path / 'notes.chart', notes, beats, name='Test "Song"', artist='Tester')
    out = parse_chart(tmp_path / 'notes.chart')

    for d in src.difficulties_present():
        want, got = src.events_seconds(d), out.events_seconds(d)
        assert [f for _, f, _ in got] == [f for _, f, _ in want]
        assert np.allclose([t for t, _, _ in got], [t for t, _, _ in want], atol=1e-3)
        starts = times_from_beat_positions([b for b, _, _ in notes[d]], beats)
        ends = times_from_beat_positions([b + s for b, _, s in notes[d]], beats)
        assert np.allclose([s for _, _, s in got], ends - starts, atol=1e-3)


def test_export_follows_irregular_beats(tmp_path):
    rng = np.random.default_rng(0)
    beats = 1.3 + np.cumsum(rng.uniform(0.35, 0.65, 400))
    positions = np.sort(rng.choice(399 * 48, 300, replace=False)) / 48
    frets = [1 << int(rng.integers(5)) for _ in positions]
    frets[0] |= OPEN_BIT
    notes = {'hard': [(float(p), f, 0.0) for p, f in zip(positions, frets, strict=True)]}
    export_chart(tmp_path / 'notes.chart', notes, beats)

    got = parse_chart(tmp_path / 'notes.chart').events_seconds('hard')
    want = times_from_beat_positions(positions, beats)
    assert np.abs(np.array([t for t, _, _ in got]) - want).max() < 1e-3
    assert [f for _, f, _ in got] == frets


def test_export_song_ini(tmp_path):
    export_song_ini(tmp_path / 'song.ini', 'Test Song', 'Tester', song_length_s=61.25)
    assert parse_ini(tmp_path / 'song.ini') == {
        'name': 'Test Song',
        'artist': 'Tester',
        'charter': 'Ancora',
        'song_length': '61250',
    }
