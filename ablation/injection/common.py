"""复用主实验参数，独立管理两种消融的输出。"""

import argparse

import yaml

from graph_match.common import load_config as load_graph_config
from utils.path_utils import resolve_path


VARIANTS = ('macro_only', 'micro_only')


def load_config(path, variant):
    if variant not in VARIANTS:
        raise ValueError(f'未知消融实验: {variant}')
    with open(resolve_path(path), encoding='utf-8') as f:
        overrides = yaml.safe_load(f)['ablation'][variant]
    config = load_graph_config('configs/graph_match.yaml')
    # 输出路径必须由消融配置指定，避免误用主实验的保存目录。
    for section, key in (('data', 'output_filename'), ('training', 'output_dir'),
                         ('training', 'log_dir')):
        if not overrides.get(section, {}).get(key):
            raise ValueError(f'ablation.{variant}.{section}.{key} 不能为空')
    for section, values in overrides.items():
        config[section].update(values)
    config['model']['injection_mode'] = variant
    return config


def parse_args(infer=False):
    parser = argparse.ArgumentParser(description='GraphMatch 单通路注入消融')
    parser.add_argument('--config', default='configs/ablation.yaml')
    parser.add_argument('--variant', required=True, choices=VARIANTS)
    if infer:
        parser.add_argument('--ckpt', default=None)
        parser.add_argument('--dataset', default=None, help='只评估指定数据集')
    return parser.parse_args()
