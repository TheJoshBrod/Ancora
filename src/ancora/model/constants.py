from ancora.data.tokenizer.constants import SUSTAIN_CLASSES

FEATURE_FILES = {'mel': 'mel_beat48', 'encodec': 'audio_codes'}
WINDOW_BEATS = 32
MEL_BINS = 80
MEL_PATCH = 4
ENCODEC_FPS = 75
ENCODEC_CODEBOOKS = 8
ENCODEC_BINS = 1024
N_SUSTAIN = len(SUSTAIN_CLASSES)
GENERATE_BATCH = 16
FRET_TOP_P = 0.9
