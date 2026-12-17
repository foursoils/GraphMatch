"""将单通路预测写入各数据集的 ablation_results。"""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ablation.injection.common import load_config, parse_args
from graph_match.common import launch_multigpu


def main():
    args = parse_args(infer=True)
    config = load_config(args.config, args.variant)
    launch_multigpu(config, 'infer')
    from graph_match.evaluate import run_evaluation
    run_evaluation(config, args.ckpt, args.dataset, result_dir='ablation_results')


if __name__ == '__main__':
    main()
