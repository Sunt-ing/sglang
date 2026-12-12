"""CPU regression tests for LFM2 short-conv speculative tree metadata forwarding."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.layers.attention.linear.short_conv_backend import (
    ShortConvAttnBackend,
    ShortConvMetadata,
)
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.lfm2 import shortconv_target_verify
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestLfm2ShortConvTreeMetadata(unittest.TestCase):
    def test_conv_state_metadata_forwards_speculative_tree_links(self):
        next_token = torch.tensor([[1, -1]], dtype=torch.int64)
        next_sibling = torch.tensor([[-1, -1]], dtype=torch.int64)
        parent_token = torch.tensor([[-1, 0]], dtype=torch.int64)

        backend = ShortConvAttnBackend.__new__(ShortConvAttnBackend)
        backend.state_layer_cache = MagicMock(return_value="layer_cache_sentinel")
        backend._cache_indices = torch.tensor([0], dtype=torch.int64)
        backend._has_initial_state = None
        backend._slot_ids_cpu = None
        backend._has_prefix_cpu = None
        backend.req_to_token_pool = SimpleNamespace(size=8)
        backend.forward_metadata = SimpleNamespace(
            query_start_loc=None,
            verify_scratch_rows=None,
            retrieve_next_token=next_token,
            retrieve_next_sibling=next_sibling,
            retrieve_parent_token=parent_token,
        )
        forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            req_pool_indices=torch.tensor([0], dtype=torch.int32),
        )

        meta = backend.conv_state_metadata(0, forward_batch)
        self.assertIs(meta.retrieve_next_token, next_token)
        self.assertIs(meta.retrieve_next_sibling, next_sibling)
        self.assertIs(meta.retrieve_parent_token, parent_token)

    def test_shortconv_target_verify_passes_tree_links_to_kernel(self):
        bs, draft_token_num, dim = 1, 4, 8
        next_token = torch.tensor([[1, 2, -1, -1]], dtype=torch.int64)
        next_sibling = torch.tensor([[-1, 3, -1, -1]], dtype=torch.int64)
        parent_token = torch.tensor([[-1, 0, 1, 0]], dtype=torch.int64)

        layer_cache = MambaPool.SpeculativeState(
            conv=[torch.zeros(2, dim, 2)],
            temporal=None,
            intermediate_ssm=None,
            intermediate_conv_window=[torch.zeros(2, draft_token_num, dim, 2)],
        )
        meta = ShortConvMetadata(
            layer_cache=layer_cache,
            cache_indices=torch.tensor([0], dtype=torch.int64),
            verify_scratch_rows=torch.tensor([0], dtype=torch.int32),
            retrieve_next_token=next_token,
            retrieve_next_sibling=next_sibling,
            retrieve_parent_token=parent_token,
        )
        conv = SimpleNamespace(
            conv_weight=torch.zeros(dim, 3),
            conv_bias=None,
            _intermediate_state_indices=torch.arange(4, dtype=torch.int32),
        )
        bx = torch.randn(bs * draft_token_num, dim)

        captured = {}

        def fake_kernel(x, *args, **kwargs):
            captured.update(kwargs)
            return torch.zeros_like(x)

        with patch(
            "sglang.srt.models.lfm2.causal_conv1d_update_triton",
            side_effect=fake_kernel,
        ):
            out = shortconv_target_verify(
                conv, bx, meta, draft_token_num=draft_token_num, arch="LFM2"
            )

        self.assertEqual(tuple(out.shape), (bs * draft_token_num, dim))
        self.assertIs(captured["retrieve_next_token"], next_token)
        self.assertIs(captured["retrieve_next_sibling"], next_sibling)
        self.assertIs(captured["retrieve_parent_token"], parent_token)


if __name__ == "__main__":
    unittest.main()
