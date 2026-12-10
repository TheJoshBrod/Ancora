from ancora.charter.schemas import OnsetStyle

# densities are the per-difficulty averages audio2chart reports for ~10k community charts
ONSET_STYLES = {
    'easy': OnsetStyle(step_beats=1.0, notes_per_min=105, n_lanes=3, chord_fraction=0.0),
    'medium': OnsetStyle(step_beats=0.5, notes_per_min=145, n_lanes=4, chord_fraction=0.0),
    'hard': OnsetStyle(step_beats=0.25, notes_per_min=206, n_lanes=5, chord_fraction=0.05),
    'expert': OnsetStyle(step_beats=0.25, notes_per_min=295, n_lanes=5, chord_fraction=0.1),
}

HOP_S = 0.01
N_MELS = 80
PEAK_WINDOW_S = 0.03
MIN_STRENGTH_RATIO = 0.1
LANE_CONTEXT_NOTES = 8
MIN_SUSTAIN_GAP_BEATS = 1.5
SUSTAIN_RELEASE_BEATS = 0.5
FRET_TEMPERATURE = 0.8
