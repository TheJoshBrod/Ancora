import hashlib
import logging
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from ancora.data.audio.constants import AUDIO_EXTS, MAX_AUDIO_S, SR
from ancora.data.audio.encoders.encodec import EncodecCodes
from ancora.data.audio.services import (
    audio_duration_s,
    build_encoders,
    find_audio_stems,
    load_song_audio,
    save_features,
)
from ancora.data.beats.constants import SNAP_GRID
from ancora.data.beats.services import BeatThisTracker, beat_positions, extend_beats
from ancora.data.chart.constants import DIFF_ABBR, DIFFICULTIES
from ancora.data.chart.services import load_chart, parse_ini
from ancora.data.sng import extract_sng
from ancora.data.split import song_keys
from ancora.data.tokenizer.constants import DEFAULT_SUSTAIN_CUTOFF_BEATS
from ancora.data.tokenizer.services import (
    save_tokens,
    subdivision_times,
    tokenize,
    write_vocab_config,
)

logger = logging.getLogger(__name__)

MANIFEST_COLUMNS = (
    [
        'song_id',
        'title',
        'artist',
        'charter',
        'source_dir',
        'source_folder',
        'duplicate_of',
        'chart_format',
        'resolution',
        'difficulties',
        'n_notes_total',
    ]
    + [f'n_notes_{d}' for d in DIFFICULTIES]
    + [f'offgrid_{d}' for d in DIFFICULTIES]
    + [
        'collisions',
        'n_beats',
        'min_ioi_ms',
        'duration_s',
        'has_guitar_stem',
        'n_sections',
        'status',
        'error_msg',
        'alignment_suspect',
        'outlier_length',
    ]
)


def load_manifest(manifest_path):
    if Path(manifest_path).exists():
        df = pd.read_csv(manifest_path)
        for col in MANIFEST_COLUMNS:
            if col not in df.columns:
                df[col] = ''
        return df
    return pd.DataFrame(columns=MANIFEST_COLUMNS)


def collect_song_folders(source_dir, out_dir):
    source = Path(source_dir)
    extract_root = Path(out_dir) / 'extracted'
    found = []
    for entry in sorted(source.iterdir()):
        if entry.is_dir():
            found.append((entry, 'folder'))
        elif entry.suffix.lower() == '.sng':
            dest = extract_root / entry.stem
            if not (dest / 'song.ini').exists() and not any(dest.glob('notes.*')):
                try:
                    meta = extract_sng(str(entry), str(dest))
                except Exception as e:
                    logger.warning("Failed to extract %s: %s", entry.name, e)
                    continue
                # .sng stores song.ini fields in its metadata block
                if meta and not (dest / 'song.ini').exists():
                    with (dest / 'song.ini').open('w', encoding='utf-8') as f:
                        f.write('[song]\n')
                        for k, v in meta.items():
                            f.write(f'{k} = {v}\n')
            found.append((dest, 'sng'))
    return found


def make_song_ids(folders):
    base = ["".join(c for c in f.name if c.isalnum()) for f in folders]
    counts = Counter(base)
    ids = []
    for f, b in zip(folders, base, strict=True):
        if counts[b] > 1:
            b = f"{b}_{hashlib.md5(str(f).encode()).hexdigest()[:6]}"
        ids.append(b)
    return ids


def catalog_row(folder, kind, source_dir, song_id):
    ini = parse_ini(str(folder / 'song.ini'))
    audio = [
        p
        for p in folder.iterdir()
        if p.suffix.lower() in AUDIO_EXTS and not p.name.lower().startswith(('preview', 'crowd'))
    ]
    fmt = (
        'chart'
        if (folder / 'notes.chart').exists()
        else 'mid'
        if (folder / 'notes.mid').exists()
        else ''
    )
    diffs, error = '', ''
    try:
        chart = load_chart(str(folder))
        if chart is not None:
            diffs = ''.join(DIFF_ABBR[d] for d in chart.difficulties_present())
    except Exception as e:
        error = str(e)
    artist, title = ini.get('artist', 'Unknown'), ini.get('name', 'Unknown')
    return {
        'song_id': song_id,
        'source_dir': str(source_dir),
        'folder': folder.name,
        'kind': kind,
        'artist': artist,
        'title': title,
        'charter': ini.get('charter', ini.get('frets', '')),
        'chart_format': fmt,
        'difficulties': diffs,
        'n_audio_files': len(audio),
        'has_guitar_stem': len(audio) > 1 and any(p.stem.lower() == 'guitar' for p in audio),
        'group_key': sorted(song_keys(artist, title))[0],
        'duplicate_of': '',
        'error_msg': error,
    }


def build_catalog(sources, out_dir):
    entries = []
    for src in sources:
        for folder, kind in collect_song_folders(src, out_dir):
            entries.append((folder, kind, src))
    ids = make_song_ids([f for f, _, _ in entries])
    rows = [catalog_row(f, k, s, sid) for (f, k, s), sid in zip(entries, ids, strict=True)]
    catalog = pd.DataFrame(rows)
    primary = {}
    for i in sorted(range(len(rows)), key=lambda i: not _readable(rows[i])):
        key = rows[i]['group_key']
        if key in primary:
            catalog.at[i, 'duplicate_of'] = primary[key]
        else:
            primary[key] = rows[i]['song_id']
    return catalog, {sid: (f, s) for (f, _, s), sid in zip(entries, ids, strict=True)}


def _readable(row):
    return row['error_msg'] == '' and row['difficulties'] != ''


def sustain_cutoff_beats(chart):
    raw = chart.ini.get('sustain_cutoff_threshold', '')
    try:
        ticks = float(raw)
        if ticks > 0:
            return ticks / chart.resolution
    except ValueError:
        pass
    return DEFAULT_SUSTAIN_CUTOFF_BEATS


def song_folder(data_dir, row):
    folder = Path(row['source_dir']) / row['source_folder']
    return folder if folder.is_dir() else Path(data_dir) / 'extracted' / row['source_folder']


def tokenize_on_beats(chart, beats, sustain_cutoff, name='tracker', grid=None):
    tokens, n_offgrid = {}, 0
    for d in chart.difficulties_present():
        notes = chart.notes[d]
        ticks = np.array([n.tick for n in notes], dtype=np.int64)
        ends = ticks + np.array([n.length for n in notes], dtype=np.int64)
        starts = beat_positions(chart.ticks_to_seconds(ticks), beats)
        if grid:
            starts = np.round(starts * grid) / grid
        res = tokenize(
            starts,
            beat_positions(chart.ticks_to_seconds(ends), beats),
            np.array([n.frets for n in notes], dtype=np.int64),
            np.array([n.flags for n in notes], dtype=np.int64),
            n_beats=len(beats),
            sustain_cutoff=sustain_cutoff,
        )
        tokens[f'{d}_{name}_tokens'] = res.tokens
        tokens[f'{d}_{name}_sustain'] = res.sustain
        tokens[f'{d}_{name}_flags'] = res.flags
        n_offgrid += res.stats.n_offgrid
    return tokens, n_offgrid


def save_snapped_tokens(song_dir, chart, beats):
    cutoff = sustain_cutoff_beats(chart)
    tokens, _ = tokenize_on_beats(chart, beats, cutoff, 'tracker16', SNAP_GRID)
    np.savez_compressed(Path(song_dir) / 'tokens_tracker16.npz', **tokens)


def resample_frames(frames, from_times, to_times):
    frames = np.asarray(frames, dtype=np.float32)
    out = np.stack([np.interp(to_times, from_times, col) for col in frames.T], axis=1)
    return out.astype(np.float16)


def save_tracker_beats(song_dir, chart, mix, tracker, encoders, resample_saved=False):
    beats, downbeats = tracker.track(mix)
    beats = extend_beats(beats, mix.shape[1] / SR)
    tokens, n_offgrid = tokenize_on_beats(chart, beats, sustain_cutoff_beats(chart))
    song_dir = Path(song_dir)
    song_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(song_dir / 'beats_tracker.npz', beats=beats, downbeats=downbeats)
    np.savez_compressed(song_dir / 'tokens_tracker.npz', **tokens)
    save_snapped_tokens(song_dir, chart, beats)
    beat_synced = [e for e in encoders if e.beat_synced]
    if not resample_saved:
        save_features(song_dir, beat_synced, mix, subdivision_times(beats), suffix='_tracker')
        return n_offgrid
    chart_times = subdivision_times(np.load(song_dir / 'chart.npz')['beats_chart'])
    for encoder in beat_synced:
        saved = np.load(song_dir / f'{encoder.filename}.npy')
        resampled = resample_frames(saved, chart_times, subdivision_times(beats))
        np.save(song_dir / f'{encoder.filename}_tracker.npy', resampled)
    return n_offgrid


def process_folder(folder, source_dir, song_id, out_dir, encoders, guitar_stem, tracker=None):
    ini = parse_ini(str(folder / 'song.ini'))
    row: dict[str, Any] = {c: '' for c in MANIFEST_COLUMNS}
    row.update(
        song_id=song_id,
        title=ini.get('name', 'Unknown'),
        artist=ini.get('artist', 'Unknown'),
        charter=ini.get('charter', ini.get('frets', '')),
        source_dir=str(source_dir),
        source_folder=folder.name,
        status='done',
        n_notes_total=0,
        collisions=0,
        duration_s=0.0,
        min_ioi_ms=0.0,
        has_guitar_stem=False,
        alignment_suspect=False,
        outlier_length=False,
    )
    for d in DIFFICULTIES:
        row[f'n_notes_{d}'] = 0
        row[f'offgrid_{d}'] = 0
    try:
        chart = load_chart(str(folder))
        if chart is None:
            row.update(status='skipped', error_msg='No notes.chart or notes.mid')
            return row
        present = chart.difficulties_present()
        row.update(
            chart_format=chart.fmt,
            resolution=chart.resolution,
            difficulties=''.join(DIFF_ABBR[d] for d in present),
            n_sections=len(chart.sections),
        )
        if not present:
            row.update(status='skipped', error_msg='No lead guitar notes')
            return row
        duration_s = audio_duration_s(find_audio_stems(str(folder)))
        if duration_s > MAX_AUDIO_S:
            row.update(
                status='skipped',
                duration_s=duration_s,
                error_msg=f'Audio is {duration_s / 60:.0f} min (limit {MAX_AUDIO_S // 60})',
            )
            return row

        song_dir = Path(out_dir) / 'tokens' / song_id
        beats_chart = chart.beat_times()
        cutoff = sustain_cutoff_beats(chart)
        raw, tok = {}, {}
        raw['beats_chart'] = beats_chart
        raw['downbeats_chart_idx'] = chart.downbeat_indices(len(beats_chart))
        raw['resolution'] = np.array(chart.resolution)
        raw['section_ticks'] = np.array([t for t, _ in chart.sections], dtype=np.int64)
        raw['section_names'] = np.array([n for _, n in chart.sections], dtype=str)

        last_note_s, top_diff_times = 0.0, None
        for d in present:
            notes = chart.notes[d]
            ticks = np.array([n.tick for n in notes], dtype=np.int64)
            lengths = np.array([n.length for n in notes], dtype=np.int64)
            frets = np.array([n.frets for n in notes], dtype=np.int64)
            flags = np.array([n.flags for n in notes], dtype=np.int64)
            times = chart.ticks_to_seconds(ticks)
            raw.update(
                {
                    f'{d}_tick': ticks,
                    f'{d}_length': lengths,
                    f'{d}_frets': frets.astype(np.uint8),
                    f'{d}_flags': flags.astype(np.uint8),
                    f'{d}_time_s': times,
                    f'{d}_end_s': chart.ticks_to_seconds(ticks + lengths),
                    f'{d}_star_power': np.array(
                        chart.star_power.get(d, []), dtype=np.int64
                    ).reshape(-1, 2),
                }
            )
            res = tokenize(
                ticks / chart.resolution,
                (ticks + lengths) / chart.resolution,
                frets,
                flags,
                n_beats=len(beats_chart),
                sustain_cutoff=cutoff,
            )
            tok[f'{d}_chart_tokens'] = res.tokens
            tok[f'{d}_chart_sustain'] = res.sustain
            tok[f'{d}_chart_flags'] = res.flags
            row[f'n_notes_{d}'] = res.stats.n_notes
            row[f'offgrid_{d}'] = res.stats.n_offgrid
            row['collisions'] += res.stats.n_collisions
            row['n_notes_total'] += res.stats.n_notes
            last_note_s = max(last_note_s, float(times.max()))
            top_diff_times = times
        if top_diff_times is not None and len(top_diff_times) > 1:
            row['min_ioi_ms'] = (
                float(np.diff(np.unique(top_diff_times)).min() * 1000.0)
                if len(np.unique(top_diff_times)) > 1
                else 0.0
            )
        row['n_beats'] = len(beats_chart)

        mix, guitar = load_song_audio(str(folder), guitar_stem=guitar_stem)
        if mix is None:
            row.update(status='error', error_msg='Audio loading failed')
            return row
        row['duration_s'] = mix.shape[1] / SR
        row['outlier_length'] = row['duration_s'] > 600
        row['alignment_suspect'] = (
            last_note_s > row['duration_s'] or (row['duration_s'] - last_note_s) > 60
        )

        sub_times = subdivision_times(beats_chart)
        save_features(song_dir, encoders, mix, sub_times)
        if guitar is not None:
            save_features(song_dir, encoders, guitar, sub_times, suffix='_guitar')
            row['has_guitar_stem'] = True

        song_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(song_dir / 'chart.npz', **raw)
        save_tokens(out_dir, song_id, tok)
        if tracker is not None:
            save_tracker_beats(song_dir, chart, mix, tracker, encoders)
    except Exception as e:
        row.update(status='error', error_msg=f'{type(e).__name__}: {e}')
    return row


def run(
    sources,
    out_dir,
    catalog_only=False,
    limit=None,
    features=('encodec',),
    guitar_stem=False,
    primary_only=False,
    reprocess=False,
    workers=1,
    track_beats=False,
):
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    catalog, locations = build_catalog(sources, out_dir)
    catalog.to_csv(out_dir / 'catalog.csv', index=False)
    n_dup = int((catalog['duplicate_of'] != '').to_numpy().sum()) if len(catalog) else 0
    logger.info(
        "Catalog: %d charts from %d source(s), %d duplicates -> %s",
        len(catalog),
        len(sources),
        n_dup,
        out_dir / 'catalog.csv',
    )
    if catalog_only:
        return

    write_vocab_config(out_dir)
    manifest_path = out_dir / 'manifest.csv'
    manifest = load_manifest(manifest_path)
    done_ids = set() if reprocess else set(manifest[manifest['status'] == 'done']['song_id'])

    todo = catalog[catalog['duplicate_of'] == ''] if primary_only else catalog
    jobs = [
        (song_id, *locations[song_id], duplicate_of)
        for song_id, duplicate_of in zip(todo['song_id'], todo['duplicate_of'], strict=True)
        if song_id not in done_ids
    ][:limit]
    logger.info("Processing %d songs with %d worker(s)", len(jobs), workers)

    for i, (row, folder) in enumerate(
        _process_jobs(jobs, out_dir, tuple(features), guitar_stem, workers, track_beats), 1
    ):
        logger.info(
            "[%d/%d] %s -> %s: %s notes [%s]%s",
            i,
            len(jobs),
            folder.name,
            row['status'],
            row['n_notes_total'],
            row['difficulties'],
            f" ({row['error_msg']})" if row['error_msg'] else '',
        )
        manifest = manifest.loc[manifest['song_id'] != row['song_id']]
        manifest = pd.concat([manifest, pd.DataFrame([row])], ignore_index=True)
        manifest.to_csv(manifest_path, index=False)

    logger.info("Done. Processed %d songs. Manifest: %s", len(jobs), manifest_path)


@cache
def _worker_encoders(features):
    return build_encoders(features)


@cache
def _worker_tracker():
    return BeatThisTracker()


def _process_job(job, out_dir, features, guitar_stem, track_beats):
    song_id, folder, source_dir, duplicate_of = job
    tracker = _worker_tracker() if track_beats else None
    row = process_folder(
        folder, source_dir, song_id, out_dir, _worker_encoders(features), guitar_stem, tracker
    )
    row['duplicate_of'] = duplicate_of
    return row, folder


def _process_jobs(jobs, out_dir, features, guitar_stem, workers, track_beats=False):
    args = (out_dir, features, guitar_stem, track_beats)
    if workers <= 1:
        for job in jobs:
            yield _process_job(job, *args)
        return
    # CUDA cannot be used in forked children, so workers are spawned
    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        futures = [pool.submit(_process_job, job, *args) for job in jobs]
        for future in as_completed(futures):
            yield future.result()


def _snap_tracked(song_dir, folder):
    chart = load_chart(str(folder))
    if chart is None:
        logger.warning("Skipping %s: no chart in %s", song_dir.name, folder)
        return 0
    save_snapped_tokens(song_dir, chart, np.load(song_dir / 'beats_tracker.npz')['beats'])
    return 1


def track_existing(out_dir, features=('mel',), limit=None, from_codes=False):
    out_dir = Path(out_dir).resolve()
    manifest = load_manifest(out_dir / 'manifest.csv')
    encoders = build_encoders(features)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    codec = EncodecCodes(device) if from_codes else None
    tracker = BeatThisTracker()
    processed, decoded, n_offgrid, snapped = 0, 0, 0, 0
    for _, row in manifest[manifest['status'] == 'done'].iterrows():
        if limit is not None and processed >= limit:
            break
        song_dir = out_dir / 'tokens' / str(row['song_id'])
        folder = song_folder(out_dir, row)
        if (song_dir / 'beats_tracker.npz').exists():
            if not (song_dir / 'tokens_tracker16.npz').exists():
                snapped += _snap_tracked(song_dir, folder)
            continue
        codes_path = song_dir / f'{EncodecCodes.filename}.npy'
        try:
            chart = load_chart(str(folder))
            if chart is None:
                raise ValueError(f'no chart in {folder}')
            mix = load_song_audio(str(folder))[0]
            resample_saved = False
            if mix is None and codec is not None and codes_path.exists():
                mix = codec.decode(np.load(codes_path))
                resample_saved = True
                decoded += 1
            if mix is None:
                raise ValueError(f'no audio in {folder}')
            n_offgrid += save_tracker_beats(song_dir, chart, mix, tracker, encoders, resample_saved)
        except Exception as e:
            logger.warning("Skipping %s: %s: %s", row['song_id'], type(e).__name__, e)
            continue
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        processed += 1
        if processed % 100 == 0:
            logger.info("Tracked %d songs", processed)
    logger.info(
        "Done. Tracked %d songs (%d from EnCodec codes); %d notes off the tracker grid; "
        "added 16th-snapped tokens to %d already tracked",
        processed,
        decoded,
        n_offgrid,
        snapped,
    )
