import argparse
import logging
import sys

from ancora.charter.constants import FRET_TEMPERATURE
from ancora.charter.services import CHARTERS, build_charter
from ancora.eval.harness import read_rows, run
from ancora.eval.services import paired_compare

COLUMNS = (
    ('n_charts', 'charts', '{:d}'),
    ('f1', 'F1', '{:.3f}'),
    ('f1_pooled', 'F1 pool', '{:.3f}'),
    ('f1_50ms', 'F1@50ms', '{:.3f}'),
    ('precision', 'prec', '{:.3f}'),
    ('recall', 'recall', '{:.3f}'),
    ('lane_accuracy', 'lane', '{:.3f}'),
    ('contour_accuracy', 'contour', '{:.3f}'),
    ('count_ratio', 'count', '{:.2f}'),
    ('offset_s', 'offset', '{:+.3f}'),
)
GRID_COLUMNS = (
    ('grid_f1', 'grid F1', '{:.3f}'),
    ('f1_aligned', 'F1 tight', '{:.3f}'),
    ('f1_over_grid', 'vs grid', '{:+.3f}'),
    ('beat_pattern', 'pattern', '{:.3f}'),
    ('rhythm_divergence', 'rhythm', '{:.3f}'),
    ('repeat_rate', 'repeat', '{:.2f}'),
    ('repeat_rate_ref', 'rep ref', '{:.2f}'),
    ('longest_run', 'run', '{:.0f}'),
    ('longest_run_ref', 'run ref', '{:.0f}'),
)
COMPARE_METRICS = ('f1', 'f1_over_grid', 'beat_pattern', 'lane_accuracy', 'contour_accuracy')


def print_summary(summary, columns=COLUMNS):
    print(f"{'':8}" + ''.join(f'{title:>9}' for _, title, _ in columns))
    for group, stats in summary.items():
        print(f'{group:8}' + ''.join(f'{fmt.format(stats[k]):>9}' for k, _, fmt in columns))


def print_comparison(baseline_rows, rows):
    print('\nvs baseline (per-song mean, paired sign-flip test):')
    for metric in COMPARE_METRICS:
        if metric not in baseline_rows[0] or metric not in rows[0]:
            continue
        c = paired_compare(baseline_rows, rows, metric)
        print(
            f"{metric:14} delta {c['mean_delta']:+.3f}  p={c['p_value']:.3f}  "
            f"better/worse/tie {c['better']}/{c['worse']}/{c['tie']} of {c['n_songs']} songs"
        )


def main():
    parser = argparse.ArgumentParser(
        description='Chart held-out songs with a charter and score them against their charts. '
        'See docs/evaluation.md.'
    )
    parser.add_argument('--data', default='data', help='Preprocessed data folder')
    parser.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    parser.add_argument('--charter', default='model', choices=list(CHARTERS))
    parser.add_argument('--checkpoint', help='Model checkpoint (for --charter model)')
    parser.add_argument('--device', default='', help='Model device (default: cuda if available)')
    parser.add_argument(
        '--fret-temperature',
        type=float,
        default=FRET_TEMPERATURE,
        help='Sampling temperature for model frets; 0 picks the most likely fret',
    )
    parser.add_argument(
        '--timing-temperature',
        type=float,
        default=0.0,
        help='Sampling temperature for note timing; 0 (default) picks the most likely position',
    )
    parser.add_argument(
        '--note-bias',
        type=float,
        nargs='+',
        default=[0.0],
        help='Subtracted from note logits; higher writes fewer notes. One value, or four for '
        'easy medium hard expert',
    )
    parser.add_argument(
        '--beats',
        default='chart',
        choices=['chart', 'tracker', 'tracker16'],
        help="Beats the charter gets: the chart's tempo map or Beat This! beats (default: chart)",
    )
    parser.add_argument('--out', required=True, help='Folder for rows.jsonl and summary.json')
    parser.add_argument('--limit', type=int, default=None, help='Evaluate at most N songs')
    parser.add_argument('--baseline', help="Another run's rows.jsonl to compare against")
    args = parser.parse_args()

    if args.charter == 'model' and not args.checkpoint:
        parser.error('--charter model needs --checkpoint')
    logging.basicConfig(level=logging.INFO, format='%(message)s', stream=sys.stdout)
    kwargs = (
        {
            'checkpoint': args.checkpoint,
            'device': args.device,
            'fret_temperature': args.fret_temperature,
            'note_bias': args.note_bias,
            'timing_temperature': args.timing_temperature,
        }
        if args.charter == 'model'
        else {}
    )
    rows, summary = run(
        args.data,
        args.out,
        build_charter(args.charter, **kwargs),
        args.split,
        args.limit,
        args.beats,
    )
    print_summary(summary)
    print('\nvs the best metronome on the chart\'s own beats (aligned within ±25 ms):')
    print_summary(summary, GRID_COLUMNS)
    if args.baseline:
        print_comparison(read_rows(args.baseline), rows)


if __name__ == '__main__':
    main()
