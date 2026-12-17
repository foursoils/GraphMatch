"""CPU tests for the two injection ablations, with no pretrained downloads."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import torch
import yaml
from transformers import Gemma3ForCausalLM, Gemma3TextConfig

from ablation.injection.common import VARIANTS, load_config
from graph_match.common import load_config as load_base
from graph_match.evaluate import load_checkpoint, run_evaluation
from graph_match.model import LLMGraphModel
from utils.path_utils import resolve_path


class InjectionTest(unittest.TestCase):
    def test_branches(self):
        torch.manual_seed(42)
        for mode in (*VARIANTS, 'both'):
            with self.subTest(mode=mode):
                cfg = load_base('configs/graph_match.yaml') if mode == 'both' else load_config(
                    'configs/ablation.yaml', mode)
                cfg['model']['inject_layer'] = 0
                cfg['gmn'].update(in_dim=8, hidden_dim=8)
                tiny = Gemma3ForCausalLM(Gemma3TextConfig(
                    vocab_size=64, hidden_size=32, intermediate_size=64,
                    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                    head_dim=8, query_pre_attn_scalar=8, attn_implementation='eager',
                    layer_types=['sliding_attention', 'full_attention'],
                ))
                with patch('graph_match.model.AutoTokenizer.from_pretrained'), patch(
                    'graph_match.model.AutoModelForCausalLM.from_pretrained', return_value=tiny
                ):
                    model = LLMGraphModel(cfg, device=torch.device('cpu'), apply_lora=False)
                macro, micro = mode != 'micro_only', mode != 'macro_only'
                self.assertEqual(model._orig_attn_forward is not None, macro)
                self.assertEqual(len(model._hook_handles), int(micro))
                self.assertEqual(model.macro_bias.alpha_macro.requires_grad, macro)
                self.assertEqual(model.cross_attn_layer.alpha_micro.requires_grad, micro)
                self.assertEqual(any(p.requires_grad for p in model.projector.parameters()), micro)
                batch = torch.tensor([0, 0, 1, 1])
                nodes = (torch.randn(4, 8), torch.randn(4, 8), None, batch, batch)
                with patch.object(model.gmn, 'forward', return_value=nodes):
                    model._graph_kv, gc, gd = model._encode_graphs({'id': [1, 2], 'graph_pair': Mock()})
                self.assertEqual(model._graph_kv is not None, micro)
                self.assertEqual(model.current_delta_h_g is not None, macro)
                self.assertEqual(gc.shape, gd.shape)
                model.llm(torch.tensor([[2, 5, 4], [2, 7, 9]])).logits[:, -1, 11].sum().backward()
                for gate, enabled in ((model.macro_bias.alpha_macro, macro),
                                      (model.cross_attn_layer.alpha_micro, micro)):
                    if enabled:
                        self.assertGreater(gate.grad.abs().item(), 0)
                    else:
                        self.assertIsNone(gate.grad)
                model.remove_hook()

    def test_checkpoint_mismatch(self):
        with patch('torch.load', return_value={'injection_mode': 'macro_only'}):
            with self.assertRaises(ValueError):
                load_checkpoint(Mock(injection_mode='micro_only'), 'best_model.pt')

    def test_result_paths(self):
        evaluation = yaml.safe_load(Path(resolve_path('configs/evaluation.yaml')).read_text('utf8'))
        base = load_base('configs/graph_match.yaml')
        outputs = {base['training']['output_dir']}
        logs = {base['training']['log_dir']}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'WiCE' / 'data_with_graph' / 'gemma_26b_tk.parquet'
            src.parent.mkdir(parents=True)
            src.touch()
            (root / 'best_model.pt').touch()
            for mode in VARIANTS:
                cfg = load_config('configs/ablation.yaml', mode)
                outputs.add(cfg['training']['output_dir'])
                logs.add(cfg['training']['log_dir'])
                self.assertEqual(cfg['lora'], base['lora'])
                self.assertEqual(cfg['gmn'], base['gmn'])
                name = cfg['data']['output_filename']
                self.assertIn(Path(name).stem, evaluation['evaluation']['models'])
                cfg['data']['data_root'] = tmp
                cfg['training']['output_dir'] = tmp
                cfg['infer'].update(gpu_ids='', num_workers=0)
                ds = Mock(df=pd.DataFrame({'id': [1, 2], 'label': [0, 1]}))
                model = Mock()
                model.inference.return_value = {'pred': ['0', '1'], 'label': [0, 1]}
                acc = Mock(is_main_process=True, device=torch.device('cpu'))
                acc.prepare.return_value = model, [{'index': [0, 1]}]
                acc.unwrap_model.return_value = model
                acc.gather_for_metrics.side_effect = lambda t: t
                with patch('graph_match.evaluate.Accelerator', return_value=acc), patch(
                    'graph_match.evaluate.LLMGraphModel', return_value=model
                ), patch('graph_match.evaluate.load_checkpoint'), patch(
                    'graph_match.evaluate.GraphMatchDataset', return_value=ds
                ), patch('graph_match.evaluate.DataLoader'):
                    run_evaluation(cfg, dataset='WiCE', result_dir='ablation_results')
                result = pd.read_parquet(root / 'WiCE' / 'ablation_results' / name)
                self.assertEqual(result.pred_label.tolist(), [0, 1])
            self.assertEqual(len(outputs), 3)
            self.assertEqual(len(logs), 3)
            self.assertFalse((root / 'WiCE' / 'our_results').exists())
