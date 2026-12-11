import argparse
import logging
import sys
from pathlib import Path

from ancora.charter.constants import FRET_TEMPERATURE
from ancora.charter.services import build_charter, chart_audio
from ancora.data.beats.services import BeatThisTracker
from ancora.data.chart.constants import DIFFICULTIES


def main():
    parser = argparse.ArgumentParser(
        description='Chart a song from its audio alone into a folder Clone Hero can load '
        '(notes.chart, song.ini and the audio).'
    )
    parser.add_argument('--audio', required=True, help='An audio file, or a folder of stems')
    parser.add_argument('--checkpoint', required=True, help='Model checkpoint')
    parser.add_argument('--out', required=True, help='Song folder to write')
    parser.add_argument('--name', help='Song title (default: the audio file or folder name)')
    parser.add_argument('--artist', default='Unknown')
    parser.add_argument('--difficulties', nargs='+', default=list(DIFFICULTIES))
    parser.add_argument('--fret-temperature', type=float, default=FRET_TEMPERATURE)
    parser.add_argument('--timing-temperature', type=float, default=0.0)
    parser.add_argument(
        '--note-bias',
        type=float,
        nargs='+',
        default=[0.0],
        help='Higher writes fewer notes; one value, or four for easy medium hard expert',
    )
    parser.add_argument('--device', default='', help='cuda or cpu (default: cuda if available)')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(message)s', stream=sys.stdout)
    charter = build_charter(
        'model',
        checkpoint=args.checkpoint,
        device=args.device,
        fret_temperature=args.fret_temperature,
        note_bias=args.note_bias,
        timing_temperature=args.timing_temperature,
    )
    notes = chart_audio(
        args.audio,
        charter,
        BeatThisTracker(args.device),
        args.out,
        args.name or Path(args.audio).stem,
        args.artist,
        args.difficulties,
    )
    for d, n in notes.items():
        print(f'{d}: {len(n)} notes')
    print(f'Wrote {args.out}')


if __name__ == '__main__':
    main()
