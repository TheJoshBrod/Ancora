import json
import logging

import pandas as pd
import pytest
from test_factories import write_audio, write_chart

from ancora.charter.services import build_charter
from ancora.data.chart.services import load_chart
from ancora.eval.harness import read_rows, run


class CopyCharter:
    name = 'copy'

    def __init__(self, folder):
        self.chart_data = load_chart(str(folder))

    def chart(self, waveform, beat_times_s, difficulty):
        res = self.chart_data.resolution
        return [(n.tick / res, n.frets, n.length / res) for n in self.chart_data.notes[difficulty]]


def _data(tmp_path, folder_name='Tester - Test Song'):
    songs, data = tmp_path / 'songs', tmp_path / 'data'
    write_chart(songs / folder_name)
    write_audio(songs / folder_name)
    data.mkdir()
    manifest = {'song_id': ['s'], 'source_dir': [str(songs)], 'source_folder': [folder_name]}
    pd.DataFrame(manifest).to_csv(data / 'manifest.csv', index=False)
    split = {'train': [], 'val': [], 'test': ['s']}
    (data / 'dataset_split.json').write_text(json.dumps(split))
    return data, songs / folder_name


def test_charting_the_reference_scores_perfectly(tmp_path):
    data, folder = _data(tmp_path)
    rows, summary = run(data, tmp_path / 'out', CopyCharter(folder))
    assert [r['difficulty'] for r in rows] == ['medium', 'expert']
    assert all(r['f1'] == 1.0 and r['lane_accuracy'] == 1.0 for r in rows)
    assert summary['all']['n_charts'] == 2
    assert read_rows(tmp_path / 'out' / 'rows.jsonl') == json.loads(json.dumps(rows))
    assert json.loads((tmp_path / 'out' / 'summary.json').read_text())['all']['f1'] == 1.0


def test_onset_charter_runs_end_to_end(tmp_path):
    data, _ = _data(tmp_path)
    rows, summary = run(data, tmp_path / 'out', build_charter('onset'))
    assert len(rows) == 2 and all(0.0 <= r['f1'] <= 1.0 for r in rows)
    assert set(summary) == {'all', 'medium', 'expert'}


def test_songs_without_a_chart_are_skipped(tmp_path):
    data, folder = _data(tmp_path)
    (folder / 'notes.chart').unlink()
    rows, summary = run(data, tmp_path / 'out', build_charter('onset'))
    assert rows == [] and summary['all']['n_charts'] == 0


def test_songs_without_audio_are_skipped(tmp_path):
    data, folder = _data(tmp_path)
    for f in folder.iterdir():
        if f.name != 'notes.chart':
            f.unlink()
    rows, summary = run(data, tmp_path / 'out', build_charter('onset'))
    assert rows == [] and summary['all']['n_charts'] == 0


def test_progress_is_logged(tmp_path, caplog):
    data, folder = _data(tmp_path)
    with caplog.at_level(logging.INFO, logger='ancora.eval.harness'):
        run(data, tmp_path / 'out', CopyCharter(folder))
    assert 'Charting song 1/1' in caplog.text


@pytest.mark.parametrize('limit', [0, 1])
def test_limit(tmp_path, limit):
    data, folder = _data(tmp_path)
    rows, _ = run(data, tmp_path / 'out', CopyCharter(folder), limit=limit)
    assert len(rows) == 2 * limit
