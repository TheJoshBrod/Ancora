import argparse
import logging
import sys

from ancora.model.constants import FEATURE_FILES
from ancora.model.schemas import ModelConfig
from ancora.training.schemas import TrainConfig
from ancora.training.services import train


def main():
    model_defaults, train_defaults = ModelConfig(), TrainConfig()
    parser = argparse.ArgumentParser(
        description='Train the chart model on preprocessed songs. See docs/training.md.'
    )
    parser.add_argument('--data', default='data', help='Preprocessed data folder (default: ./data)')
    parser.add_argument('--out', required=True, help='Run folder for checkpoints and metrics')
    parser.add_argument('--features', default=model_defaults.features, choices=list(FEATURE_FILES))
    parser.add_argument('--window-beats', type=int, default=model_defaults.window_beats)
    parser.add_argument('--d-model', type=int, default=model_defaults.d_model)
    parser.add_argument('--layers', type=int, default=model_defaults.encoder_layers)
    parser.add_argument('--dropout', type=float, default=model_defaults.dropout)
    parser.add_argument(
        '--time-embed',
        action='store_true',
        help='Give each chart token its time in the window, on the same scale as the audio',
    )
    parser.add_argument(
        '--beat-bias',
        action='store_true',
        help="Bias the decoder's attention toward the audio near each chart token's beat",
    )
    parser.add_argument('--epochs', type=int, default=train_defaults.epochs)
    parser.add_argument('--batch-size', type=int, default=train_defaults.batch_size)
    parser.add_argument('--lr', type=float, default=train_defaults.lr)
    parser.add_argument('--weight-decay', type=float, default=train_defaults.weight_decay)
    parser.add_argument('--grad-accum', type=int, default=train_defaults.grad_accum)
    parser.add_argument('--lane-shift-p', type=float, default=train_defaults.lane_shift_p)
    parser.add_argument(
        '--spec-augment', action='store_true', help='Mask and rescale mel windows while training'
    )
    parser.add_argument(
        '--fret-dropout',
        type=float,
        default=train_defaults.fret_dropout,
        help='Chance of hiding each earlier fret token from the decoder while training',
    )
    parser.add_argument(
        '--beats',
        default=train_defaults.beats,
        choices=['chart', 'tracker', 'tracker16'],
        help="Beat grid to train on: the chart's tempo map, tracker beats, or tracker beats "
        "with notes snapped to the nearest 16th (default: chart)",
    )
    parser.add_argument(
        '--beat-weight',
        type=float,
        nargs='+',
        default=list(train_defaults.beat_weight),
        help='Loss weight on BEAT and EOS targets, the "no more notes this beat" choice; '
        'above 1 penalises extra notes. One value, or four for easy medium hard expert',
    )
    parser.add_argument(
        '--eval-every',
        type=int,
        default=train_defaults.eval_every,
        help='Validate every N optimizer steps (default: 0, once per epoch)',
    )
    parser.add_argument(
        '--patience',
        type=int,
        default=train_defaults.patience,
        help='Stop after this many checks without improvement (0: never)',
    )
    parser.add_argument(
        '--val-f1-songs',
        type=int,
        default=train_defaults.val_f1_songs,
        help='Val songs charted at each check to score F1 (0: select by val loss)',
    )
    parser.add_argument('--workers', type=int, default=train_defaults.num_workers)
    parser.add_argument('--seed', type=int, default=train_defaults.seed)
    parser.add_argument('--device', default='', help='cuda or cpu (default: cuda if available)')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(message)s', stream=sys.stdout)
    model_config = ModelConfig(
        features=args.features,
        window_beats=args.window_beats,
        d_model=args.d_model,
        encoder_layers=args.layers,
        decoder_layers=args.layers,
        ff_dim=4 * args.d_model,
        dropout=args.dropout,
        time_embed=args.time_embed,
        beat_bias=args.beat_bias,
    )
    train_config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_accum=args.grad_accum,
        lane_shift_p=args.lane_shift_p,
        spec_augment=args.spec_augment,
        fret_dropout=args.fret_dropout,
        beats=args.beats,
        beat_weight=tuple(args.beat_weight),
        eval_every=args.eval_every,
        patience=args.patience,
        val_f1_songs=args.val_f1_songs,
        num_workers=args.workers,
        seed=args.seed,
        device=args.device,
    )
    best = train(args.data, args.out, model_config, train_config)
    print(f'Best checkpoint: {best}')


if __name__ == '__main__':
    main()
