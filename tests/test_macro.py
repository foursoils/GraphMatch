"""CPU regression tests for GraphMatch with a randomly initialized Gemma 3."""
import unittest
from unittest.mock import patch

import torch
from transformers import Gemma3ForCausalLM, Gemma3TextConfig

from graph_match.model import GraphMacroBias, LLMGraphModel


class MacroTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        config = Gemma3TextConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, query_pre_attn_scalar=8, layer_types=["sliding_attention", "full_attention"],
            sliding_window=8, attn_implementation="eager",
        )
        self.lm = Gemma3ForCausalLM(config).eval()
        attn = self.lm.model.layers[0].self_attn
        # Exercise the production wrapper without loading pretrained weights.
        self.graph = LLMGraphModel.__new__(LLMGraphModel)
        torch.nn.Module.__init__(self.graph)
        self.graph.head_dim = config.head_dim
        self.graph.macro_bias = GraphMacroBias(6, 4, 8)
        self.graph.current_delta_h_g = None
        attn.forward = self.graph._make_patched_self_attn_forward(attn, attn.forward)
        self.ids = torch.tensor([[2, 7, 4, 9], [2, 5, 3, 8]])

    def test_zero_gate_and_gradient(self):
        baseline = self.lm(self.ids, use_cache=False).logits.detach()
        self.graph.current_delta_h_g = torch.randn(2, 6, requires_grad=True)
        macro = self.graph.macro_bias
        logits = self.lm(self.ids, use_cache=False).logits
        torch.testing.assert_close(logits, baseline)
        logits[:, -1, 11].sum().backward()
        self.assertGreater(macro.alpha_macro.grad.abs().item(), 0)

        self.graph.zero_grad()
        with torch.no_grad():
            macro.alpha_macro.fill_(0.5)
        logits = self.lm(self.ids, use_cache=False).logits
        self.assertFalse(torch.allclose(logits, baseline))
        # The first token can only attend to itself under the causal mask.
        torch.testing.assert_close(logits[:, 0], baseline[:, 0])
        logits[:, -1, 11].sum().backward()
        for proj in macro.head_projs:
            self.assertGreater(proj.weight.grad.norm().item(), 0)
        self.assertGreater(self.graph.current_delta_h_g.grad.norm().item(), 0)

    @torch.no_grad()
    def test_cached_decoding(self):
        self.graph.eval()
        self.graph.current_delta_h_g = torch.randn(2, 6)
        self.graph.macro_bias.alpha_macro.fill_(0.5)
        expected = self.lm(self.ids, use_cache=False).logits[:, -1]
        prefix = self.lm(self.ids[:, :-1], use_cache=True)
        step = self.lm(self.ids[:, -1:], past_key_values=prefix.past_key_values, use_cache=True)
        torch.testing.assert_close(step.logits[:, -1], expected)

    def test_injection_errors_propagate(self):
        self.graph.current_delta_h_g = torch.randn(2, 6)
        with patch.object(self.graph.macro_bias, "compute_bias", side_effect=RuntimeError("macro failed")):
            with self.assertRaisesRegex(RuntimeError, "macro failed"):
                self.lm(self.ids, use_cache=False)


if __name__ == "__main__":
    unittest.main()
