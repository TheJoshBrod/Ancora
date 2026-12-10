import json
import wave
from pathlib import Path

import mido
import numpy as np

from ancora.data.audio.constants import SR
from ancora.data.tokenizer.constants import SUBDIV
from ancora.data.tokenizer.services import tokenize

CHART = """[Song]
{
  Name = "Test Song"
  Resolution = 192
  Offset = 0
}
[SyncTrack]
{
  0 = TS 4
  0 = B 120000
  768 = B 60000
}
[Events]
{
  0 = E "section Intro"
  768 = E "section Chorus 1"
}
[MediumSingle]
{
  0 = N 0 0
  192 = N 1 0
  192 = N 2 96
  384 = N 7 0
  576 = N 3 384
  576 = N 5 0
  768 = N 4 0
  768 = N 6 0
  768 = S 2 192
}
[ExpertSingle]
{
  0 = N 0 0
  64 = N 1 0
  128 = N 2 0
}
"""


def write_chart(folder, ini_delay=None):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'notes.chart').write_text(CHART)
    ini = '[song]\nname = Test Song\nartist = Tester\ncharter = Me\n'
    if ini_delay is not None:
        ini += f'delay = {ini_delay}\n'
    (folder / 'song.ini').write_text(ini)


def write_audio(folder, seconds=4.0):
    t = np.arange(int(SR * seconds)) / SR
    pcm = (0.5 * np.sin(2 * np.pi * 440 * t) * 32767).astype('<i2')
    with wave.open(str(folder / 'song.wav'), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def write_mid(path):
    mid = mido.MidiFile(ticks_per_beat=480)
    tempo = mido.MidiTrack()
    tempo.append(mido.MetaMessage('track_name', name='tempo', time=0))
    tempo.append(mido.MetaMessage('set_tempo', tempo=500000, time=0))
    tempo.append(mido.MetaMessage('time_signature', numerator=3, denominator=4, time=0))
    mid.tracks.append(tempo)

    events = mido.MidiTrack()
    events.append(mido.MetaMessage('track_name', name='EVENTS', time=0))
    events.append(mido.MetaMessage('text', text='[section verse_1]', time=0))
    events.append(mido.MetaMessage('text', text='[prc_chorus_1]', time=960))
    mid.tracks.append(events)

    g = mido.MidiTrack()
    g.append(mido.MetaMessage('track_name', name='PART GUITAR', time=0))
    g.append(mido.MetaMessage('text', text='[ENHANCED_OPENS]', time=0))
    ev = [
        (0, 'on', 72),
        (0, 'on', 73),
        (0, 'on', 77),
        (120, 'off', 72),
        (120, 'off', 73),
        (120, 'off', 77),
        (480, 'on', 71),
        (600, 'off', 71),
        (960, 'on', 104),
        (960, 'on', 116),
        (960, 'on', 74),
        (1440, 'off', 74),
        (1440, 'off', 104),
        (1440, 'off', 116),
        (0, 'on', 96),
        (240, 'off', 96),
    ]
    ev.sort(key=lambda e: (e[0], e[1] != 'off'))
    last = 0
    for tick, kind, note in ev:
        g.append(
            mido.Message(
                'note_on', note=note, velocity=100 if kind == 'on' else 0, time=tick - last
            )
        )
        last = tick
    mid.tracks.append(g)
    mid.save(path)


def write_training_song(data_dir, song_id, n_beats=12, frets=(1, 2, 4), seed=0):
    rng = np.random.default_rng(seed)
    song_dir = Path(data_dir) / 'tokens' / song_id
    song_dir.mkdir(parents=True, exist_ok=True)
    beats = 1.0 + 0.5 * np.arange(n_beats)
    starts = np.arange(n_beats - 1, dtype=np.float64)
    medium = tokenize(
        starts, starts + 0.5, [frets[i % len(frets)] for i in range(len(starts))], n_beats=n_beats
    )
    halves = np.arange(0, n_beats - 1, 0.5)
    expert = tokenize(
        halves, halves, [frets[i % len(frets)] for i in range(len(halves))], n_beats=n_beats
    )
    np.savez(
        song_dir / 'tokens.npz',
        medium_chart_tokens=medium.tokens,
        medium_chart_sustain=medium.sustain,
        expert_chart_tokens=expert.tokens,
        expert_chart_sustain=expert.sustain,
    )
    np.savez(song_dir / 'chart.npz', beats_chart=beats)
    n_mel = (n_beats - 1) * SUBDIV + 1
    np.save(song_dir / 'mel_beat48.npy', rng.normal(size=(n_mel, 80)).astype(np.float16))
    n_codes = int(np.ceil((beats[-1] + 1) * 75))
    np.save(song_dir / 'audio_codes.npy', rng.integers(0, 1024, (8, n_codes)).astype(np.int16))
    return beats


def write_tracker_files(data_dir, song_id, n_beats=8, seed=0):
    rng = np.random.default_rng(seed)
    song_dir = Path(data_dir) / 'tokens' / song_id
    beats = 0.8 * np.arange(n_beats)
    starts = np.arange(n_beats - 1, dtype=np.float64)
    medium = tokenize(starts, starts + 0.5, [1] * len(starts), n_beats=n_beats)
    np.savez(song_dir / 'beats_tracker.npz', beats=beats, downbeats=beats[::4])
    for name in ('tracker', 'tracker16'):
        np.savez(
            song_dir / f'tokens_{name}.npz',
            **{f'medium_{name}_tokens': medium.tokens, f'medium_{name}_sustain': medium.sustain},
        )
    n_mel = (n_beats - 1) * SUBDIV + 1
    np.save(song_dir / 'mel_beat48_tracker.npy', rng.normal(size=(n_mel, 80)).astype(np.float16))
    return beats


def write_training_data(data_dir, train=('a', 'b'), val=('c',), tracker=False):
    for i, song_id in enumerate([*train, *val]):
        write_training_song(data_dir, song_id, seed=i)
        if tracker:
            write_tracker_files(data_dir, song_id, seed=i)
    split = {'train': list(train), 'val': list(val), 'test': []}
    (Path(data_dir) / 'dataset_split.json').write_text(json.dumps(split))
