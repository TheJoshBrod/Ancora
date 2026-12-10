import numpy as np

from ancora.data.beats.services import beat_positions, extend_beats


def test_extend_beats_fills_to_the_song_edges():
    beats = extend_beats([2.5, 1.0, 1.5, 2.0, 2.0], duration_s=4.2)
    assert np.allclose(beats, np.arange(0.0, 4.51, 0.5))


def test_beat_positions_interpolate_inside_and_extrapolate_outside():
    beats = np.array([1.0, 1.5, 2.5])
    positions = beat_positions([1.0, 1.25, 2.0, 0.5, 3.5], beats)
    assert np.allclose(positions, [0.0, 0.5, 1.5, -1.0, 3.0])
