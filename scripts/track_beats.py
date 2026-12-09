import argparse
import logging
import sys

from ancora.data.audio.services import ENCODERS
from ancora.data.preprocess import track_existing


def main():
    parser = argparse.ArgumentParser(
        description='Add tracker beats, tokens and beat-synced features to songs already '
        'preprocessed. See docs/preprocessing.md.'
    )
    parser.add_argument('--data', default='data', help='Preprocessed data folder (default: ./data)')
    parser.add_argument(
        '--features',
        nargs='+',
        default=['mel'],
        choices=list(ENCODERS),
        help='Beat-synced features to recompute on tracker beats (default: mel)',
    )
    parser.add_argument('--limit', type=int, default=None, help='Track at most N songs')
    parser.add_argument(
        '--from-codes',
        action='store_true',
        help='For songs whose audio is gone, track beats on audio decoded from the saved '
        'EnCodec codes and resample the saved features onto the tracker grid',
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(message)s', stream=sys.stdout)
    track_existing(args.data, features=args.features, limit=args.limit, from_codes=args.from_codes)


if __name__ == '__main__':
    main()
