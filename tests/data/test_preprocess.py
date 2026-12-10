import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_factories import write_audio, write_chart

from ancora.data import preprocess as pp
from ancora.data.audio.encoders.mel import BeatSyncMel
from ancora.data.audio.services import load_song_audio
from ancora.data.chart.services import load_chart
from ancora.data.tokenizer.constants import FRETS_OFFSET, POS_OFFSET, SUBDIV
from ancora.data.tokenizer.services import subdivision_times, tokenize


def test_process_folder():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / 'src'
        for name in ('Tester - Test Song (Me)', 'Tester - Test Song (Someone Else)'):
            write_chart(src / name)
            write_audio(src / name)
        out = Path(tmp) / 'out'
        catalog, locations = pp.build_catalog([str(src)], str(out))
        assert len(catalog) == 2 and (catalog['duplicate_of'] != '').sum() == 1
        sid = catalog.loc[catalog['duplicate_of'] == '', 'song_id'].iloc[0]
        folder, source_dir = locations[sid]
        mel_encoder = BeatSyncMel('cpu')
        row = pp.process_folder(folder, source_dir, sid, str(out), [mel_encoder], False)
        assert row['status'] == 'done', row
        assert (
            row['difficulties'] == 'MX'
            and row['n_notes_medium'] == 5
            and row['n_notes_expert'] == 3
        )
        assert np.isclose(row['duration_s'], 4.0)
        song_dir = out / 'tokens' / sid
        tok = np.load(song_dir / 'tokens.npz')
        assert {'medium_chart_tokens', 'expert_chart_sustain'} <= set(tok.files)
        raw = np.load(song_dir / 'chart.npz')
        assert list(raw['section_names']) == ['Intro', 'Chorus 1']
        mel = np.load(song_dir / 'mel_beat48.npy')
        assert mel.shape == (len(subdivision_times(raw['beats_chart'])), mel_encoder.n_mels)


class FixedTracker:
    def track(self, mix):
        return np.array([0.5, 1.0, 1.5]), np.array([0.5])


def test_tokens_on_chart_beats_match_tick_tokens(tmp_path):
    write_chart(tmp_path)
    chart = load_chart(str(tmp_path))
    beats = chart.beat_times()
    tokens, _ = pp.tokenize_on_beats(chart, beats, 0.25)
    for d in chart.difficulties_present():
        notes = chart.notes[d]
        ticks = np.array([n.tick for n in notes])
        ends = ticks + np.array([n.length for n in notes])
        expected = tokenize(
            ticks / chart.resolution,
            ends / chart.resolution,
            [n.frets for n in notes],
            [n.flags for n in notes],
            n_beats=len(beats),
            sustain_cutoff=0.25,
        )
        assert np.array_equal(tokens[f'{d}_tracker_tokens'], expected.tokens)
        assert np.array_equal(tokens[f'{d}_tracker_sustain'], expected.sustain)


def test_tracker_beats_get_their_own_tokens_and_mel(tmp_path):
    folder, song_dir = tmp_path / 'song', tmp_path / 'tokens' / 's'
    write_chart(folder)
    write_audio(folder)
    mix = load_song_audio(str(folder))[0]
    pp.save_tracker_beats(
        song_dir, load_chart(str(folder)), mix, FixedTracker(), [BeatSyncMel('cpu')]
    )
    beats = np.load(song_dir / 'beats_tracker.npz')['beats']
    assert np.allclose(beats, np.arange(0.0, 4.01, 0.5))
    assert {'medium_tracker_tokens', 'expert_tracker_sustain'} <= set(
        np.load(song_dir / 'tokens_tracker.npz').files
    )
    assert np.load(song_dir / 'mel_beat48_tracker.npy').shape == ((len(beats) - 1) * 48 + 1, 80)
    assert 'medium_tracker16_tokens' in np.load(song_dir / 'tokens_tracker16.npz').files


def test_snapped_tokens_sit_on_16ths(tmp_path):
    write_chart(tmp_path)
    chart = load_chart(str(tmp_path))
    beats = chart.beat_times()
    jittered = beats + np.where(np.arange(len(beats)) % 2, 0.01, -0.01)
    tokens, _ = pp.tokenize_on_beats(chart, jittered, 0.25, 'tracker16', 4)
    for d in chart.difficulties_present():
        t = tokens[f'{d}_tracker16_tokens']
        positions = t[(t >= POS_OFFSET) & (t < FRETS_OFFSET)] - POS_OFFSET
        assert len(positions) and np.all(positions % (SUBDIV // 4) == 0)


def test_saved_features_can_be_resampled_onto_tracker_beats(tmp_path):
    folder, song_dir = tmp_path / 'song', tmp_path / 'tokens' / 's'
    write_chart(folder)
    write_audio(folder)
    song_dir.mkdir(parents=True)
    chart_beats = np.arange(0.0, 4.01, 0.25)
    np.savez(song_dir / 'chart.npz', beats_chart=chart_beats)
    chart_times = subdivision_times(chart_beats)
    np.save(song_dir / 'mel_beat48.npy', np.repeat(chart_times[:, None], 80, axis=1))
    mix = load_song_audio(str(folder))[0]
    chart = load_chart(str(folder))
    pp.save_tracker_beats(song_dir, chart, mix, FixedTracker(), [BeatSyncMel('cpu')], True)
    mel = np.load(song_dir / 'mel_beat48_tracker.npy').astype(np.float64)
    tracker_times = subdivision_times(np.load(song_dir / 'beats_tracker.npz')['beats'])
    assert np.allclose(mel[:, 0], tracker_times, atol=5e-3)


def test_catalog_primary_follows_source_order(tmp_path):
    official, chorus = tmp_path / 'official', tmp_path / 'chorus'
    broken = official / 'Tester - Test Song (Broken)'
    write_chart(broken)
    (broken / 'notes.chart').unlink()
    (broken / 'notes.mid').write_bytes(b'MThd\x00\x00\x00\x06\x00\x01')
    write_chart(official / 'Tester - Test Song (Official)')
    write_chart(chorus / 'Tester - Test Song (A Fan)')
    catalog, _ = pp.build_catalog([str(chorus), str(official)], str(tmp_path / 'out'))
    assert catalog.loc[catalog['duplicate_of'] == '', 'folder'].tolist() == [
        'Tester - Test Song (A Fan)'
    ]
    catalog, _ = pp.build_catalog([str(official), str(chorus)], str(tmp_path / 'out'))
    assert catalog.loc[catalog['duplicate_of'] == '', 'folder'].tolist() == [
        'Tester - Test Song (Official)'
    ]


def test_run_processes_every_copy(tmp_path):
    for name in ('Tester - Test Song (Me)', 'Tester - Test Song (Someone Else)'):
        write_chart(tmp_path / 'src' / name)
        write_audio(tmp_path / 'src' / name)
    pp.run([str(tmp_path / 'src')], tmp_path / 'out', features=['mel'])
    manifest = pd.read_csv(tmp_path / 'out' / 'manifest.csv', keep_default_na=False)
    assert list(manifest['status']) == ['done', 'done']
    assert (manifest['duplicate_of'] != '').sum() == 1
    pp.run([str(tmp_path / 'src')], tmp_path / 'out2', features=['mel'], primary_only=True)
    assert len(pd.read_csv(tmp_path / 'out2' / 'manifest.csv')) == 1


def test_parallel_workers_match_one_worker(tmp_path):
    for name in ('Tester - Test Song (Me)', 'Tester - Test Song (Someone Else)'):
        write_chart(tmp_path / 'src' / name)
        write_audio(tmp_path / 'src' / name)
    outputs = {}
    for workers in (1, 2):
        out = tmp_path / f'out{workers}'
        pp.run([str(tmp_path / 'src')], out, features=['mel'], workers=workers)
        manifest = pd.read_csv(out / 'manifest.csv', keep_default_na=False).sort_values('song_id')
        tokens = {
            p.relative_to(out).as_posix(): p.read_bytes() for p in (out / 'tokens').rglob('*.npy')
        }
        outputs[workers] = (manifest.drop(columns='source_dir').to_dict('records'), tokens)
    assert outputs[1] == outputs[2]
    assert len(outputs[1][1]) == 2


def test_overlong_audio_is_skipped_before_decoding(tmp_path, monkeypatch):
    monkeypatch.setattr(pp, 'MAX_AUDIO_S', 2)
    monkeypatch.setattr(pp, 'load_song_audio', lambda *a, **k: pytest.fail('decoded audio'))
    write_chart(tmp_path / 'src' / 'song')
    write_audio(tmp_path / 'src' / 'song', seconds=4.0)
    pp.run([str(tmp_path / 'src')], tmp_path / 'out', features=['mel'])
    row = pd.read_csv(tmp_path / 'out' / 'manifest.csv').iloc[0]
    assert row['status'] == 'skipped' and 'Audio is' in row['error_msg']
    assert not (tmp_path / 'out' / 'tokens' / 'song').exists()


def test_run_writes_vocab_config(tmp_path):
    write_chart(tmp_path / 'src' / 'song')
    pp.run([str(tmp_path / 'src')], tmp_path / 'out', features=['mel'], limit=0)
    assert (tmp_path / 'out' / 'tokenizer_config.json').exists()
