"""训练 Macro-only 或 Micro-only。"""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ablation.injection.common import load_config, parse_args
from graph_match.common import launch_multigpu
from utils.path_utils import resolve_path


def main():
    args = parse_args()
    config = load_config(args.config, args.variant)
    launch_multigpu(config, 'training')
    from graph_match.train import run_training
    run_training(config, resolve_path(args.config))


if __name__ == '__main__':
    main()
