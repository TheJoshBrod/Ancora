import json
import logging
from pathlib import Path

import numpy as np

from ancora.data.audio.constants import SR
from ancora.data.audio.services import find_audio_stems, load_song_audio
from ancora.data.beats.services import BeatThisTracker, extend_beats
from ancora.data.chart.services import load_chart
from ancora.data.preprocess import load_manifest, song_folder
from ancora.data.tokenizer.services import times_from_beat_positions
from ancora.eval.services import evaluate, summarize

logger = logging.getLogger(__name__)

PROGRESS_EVERY = 5


def load_songs(data_dir, split, limit=None):
    data_dir = Path(data_dir)
    song_ids = json.loads((data_dir / 'dataset_split.json').read_text())[split][:limit]
    manifest = load_manifest(data_dir / 'manifest.csv').set_index('song_id')
    songs = []
    for song_id in song_ids:
        folder = song_folder(data_dir, manifest.loc[song_id])
        chart = load_chart(str(folder)) if folder.is_dir() else None
        if chart is None or not chart.difficulties_present():
            logger.warning("Skipping %s: no chart in %s", song_id, folder)
            continue
        if not find_audio_stems(str(folder)):
            logger.warning("Skipping %s: no audio in %s", song_id, folder)
            continue
        songs.append((song_id, chart, folder))
    return songs


def tracked_beats(data_dir):
    tracker = None

    def beats_for(song_id, mix):
        nonlocal tracker
        path = Path(data_dir) / 'tokens' / song_id / 'beats_tracker.npz'
        if path.exists():
            return np.load(path)['beats']
        tracker = tracker or BeatThisTracker()
        return extend_beats(tracker.track(mix)[0], mix.shape[1] / SR)

    return beats_for


def charter_predict(charter, folders, beats_for=None):
    loaded = {}
    n_started = 0

    def predict(song_id, difficulty, beats):
        nonlocal n_started
        if song_id not in loaded:
            n_started += 1
            if n_started % PROGRESS_EVERY == 0 or n_started == len(folders):
                logger.info("Charting song %d/%d", n_started, len(folders))
            loaded.clear()
            loaded[song_id] = load_song_audio(str(folders[song_id]))[0]
        if loaded[song_id] is None:
            logger.warning("No audio for %s", song_id)
            return []
        if beats_for is not None:
            beats = beats_for(song_id, loaded[song_id])
        notes = charter.chart(loaded[song_id], beats, difficulty)
        on = times_from_beat_positions([n[0] for n in notes], beats)
        off = times_from_beat_positions([n[0] + n[2] for n in notes], beats)
        return [(float(t), int(n[1]), float(o - t)) for t, o, n in zip(on, off, notes, strict=True)]

    return predict


def read_rows(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def run(data_dir, out_dir, charter, split='test', limit=None, beats='chart'):
    songs = load_songs(data_dir, split, limit)
    logger.info("Charting %d %s songs with %s on %s beats", len(songs), split, charter.name, beats)
    predict = charter_predict(
        charter,
        {song_id: folder for song_id, _, folder in songs},
        tracked_beats(data_dir) if beats == 'tracker' else None,
    )
    rows = evaluate([(song_id, chart, chart.beat_times()) for song_id, chart, _ in songs], predict)
    summary = summarize(rows)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / 'rows.jsonl').open('w') as f:
        f.writelines(json.dumps(r, default=float) + '\n' for r in rows)
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2, default=float))
    return rows, summary
