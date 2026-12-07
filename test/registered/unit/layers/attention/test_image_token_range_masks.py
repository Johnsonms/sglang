"""Bidirectional image masks from per-token image ranges (Gemma 3 / Gemma 4).

Covers how Gemma 3 builds the ranges, the fa3 -> FA4 hand-off predicate on SM90, the FA backend's causal
fallback when a prefill cannot take an FA4 mask_mod, and trtllm_mha's
per-token K/V window bounds. CPU-only.

    python -m pytest test/registered/unit/layers/attention/test_image_token_range_masks.py -v
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention import flashattention_backend
from sglang.srt.layers.attention.flashattention_backend import (
    FlashAttentionBackend,
    fa3_can_route_image_masks_to_fa4,
)
from sglang.srt.layers.attention.trtllm_mha_backend import (
    TRTLLMHAAttnBackend,
    TRTLLMMHAMetadata,
)
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.gemma3_mm import Gemma3ForConditionalGeneration
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

FP8 = torch.float8_e4m3fn
BF16 = torch.bfloat16


class TestFa3ImageMaskRouting(CustomTestCase):
    def test_bf16_kv_routes_on_sm90_at_any_head_dim(self):
        for head_dim in (128, 256):
            self.assertTrue(
                fa3_can_route_image_masks_to_fa4((9, 0), BF16, False, head_dim)
            )

    def test_fp8_kv_routes_only_at_head_dim_256_or_512(self):
        # FA4's SM90 fp8 path casts K/V in-kernel only at head_dim 256/512;
        # Gemma-3-27B (head_dim 128) with fp8 KV must stay causal on fa3.
        self.assertFalse(fa3_can_route_image_masks_to_fa4((9, 0), FP8, True, 128))
        self.assertTrue(fa3_can_route_image_masks_to_fa4((9, 0), FP8, True, 256))
        self.assertTrue(fa3_can_route_image_masks_to_fa4((9, 0), FP8, True, 512))

    def test_kv_dtypes_fa4_cannot_read_do_not_route(self):
        # fa4_casts_fp8_kv is False for mxfp8 and other non-e4m3 caches.
        self.assertFalse(fa3_can_route_image_masks_to_fa4((9, 0), FP8, False, 256))
        self.assertFalse(
            fa3_can_route_image_masks_to_fa4((9, 0), torch.float16, False, 256)
        )

    def test_only_sm90(self):
        for capability in ((8, 0), (10, 0), (12, 0)):
            self.assertFalse(
                fa3_can_route_image_masks_to_fa4(capability, BF16, False, 256)
            )


def _fa_backend(**overrides):
    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.fa_impl_ver = 3
    backend._fa_kernels = {3: None, 4: None}
    backend.use_mla = False
    backend.local_attn_builder = None
    backend.topk = 1
    backend.fa_skip_kv_cache = False
    backend.full_cg_prefill_metadata = None
    backend.forward_metadata = SimpleNamespace(
        image_token_ranges=torch.tensor([[0, 1], [0, 1], [-1, -1]], dtype=torch.int32),
        swa_spec_metadata=None,
    )
    for name, value in overrides.items():
        setattr(backend, name, value)
    return backend


_GLOBAL_LAYER = SimpleNamespace(sliding_window_size=-1)
_EXTEND = SimpleNamespace(forward_mode=ForwardMode.EXTEND)


class TestFaImageRangesFallBackToCausal(CustomTestCase):
    def _ranges(self, backend, *, layer=_GLOBAL_LAYER, batch=_EXTEND, score_mod=None):
        with patch.object(flashattention_backend, "is_cp_active", return_value=False):
            return backend._extend_image_ranges(layer, batch, score_mod)

    def test_standard_paged_prefill_applies_the_ranges(self):
        backend = _fa_backend()
        self.assertIs(
            self._ranges(backend), backend.forward_metadata.image_token_ranges
        )

    def test_no_ranges_means_causal(self):
        backend = _fa_backend()
        backend.forward_metadata.image_token_ranges = None
        self.assertIsNone(self._ranges(backend))

    def test_unsupported_setups_stay_causal_instead_of_raising(self):
        local = SimpleNamespace(applies=lambda layer, metadata: True)
        cases = {
            "no FA4 kernels under fa3": _fa_backend(_fa_kernels={3: None}),
            "MLA": _fa_backend(use_mla=True),
            "local attention": _fa_backend(local_attn_builder=local),
            "fa_skip_kv_cache": _fa_backend(fa_skip_kv_cache=True),
        }
        spec = _fa_backend()
        spec.forward_metadata.swa_spec_metadata = object()
        cases["swa spec metadata"] = spec
        full_cg = _fa_backend()
        full_cg.full_cg_prefill_metadata = full_cg.forward_metadata
        cases["full prefill graph"] = full_cg
        for name, backend in cases.items():
            with self.subTest(name):
                self.assertIsNone(self._ranges(backend))

    def test_context_parallel_stays_causal(self):
        backend = _fa_backend()
        with patch.object(flashattention_backend, "is_cp_active", return_value=True):
            self.assertIsNone(
                backend._extend_image_ranges(_GLOBAL_LAYER, _EXTEND, None)
            )

    def test_cascade_target_verify_stays_causal(self):
        verify = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
        self.assertIsNone(self._ranges(_fa_backend(topk=2), batch=verify))
        # Sliding layers never use cascade attention, so they keep the mask.
        sliding = SimpleNamespace(sliding_window_size=1023)
        self.assertIsNotNone(
            self._ranges(_fa_backend(topk=2), layer=sliding, batch=verify)
        )

    def test_score_mod_stays_causal(self):
        self.assertIsNone(self._ranges(_fa_backend(), score_mod=object()))


def _trtllm_backend(*, cu_seqlens_q, cache_seqlens, ranges):
    backend = TRTLLMHAAttnBackend.__new__(TRTLLMHAAttnBackend)
    backend.forward_metadata = TRTLLMMHAMetadata(
        cu_seqlens_q=torch.tensor(cu_seqlens_q, dtype=torch.int32),
        cache_seqlens_int32=torch.tensor(cache_seqlens, dtype=torch.int32),
        image_token_ranges=torch.tensor(ranges, dtype=torch.int32),
    )
    return backend


def _decoder_layer(window_left):
    return SimpleNamespace(
        attn_type=AttentionType.DECODER, sliding_window_size=window_left
    )


class TestTrtllmImageWindowBounds(CustomTestCase):
    # Request 0: 3 cached tokens, extend 4 (abs 3..6), image at abs 4..5.
    # Request 1: no prefix, extend 3 (abs 0..2), image at abs 0..1.
    def _backend(self):
        ranges = [[-1, -1], [4, 5], [4, 5], [-1, -1], [0, 1], [0, 1], [-1, -1]]
        return _trtllm_backend(
            cu_seqlens_q=[0, 4, 7], cache_seqlens=[7, 3], ranges=ranges
        )

    def test_global_layer_bounds_with_prefix_and_padding(self):
        starts, ends = self._backend()._image_window_bounds(
            _decoder_layer(-1), num_q_rows=9, unsupported=False
        )
        self.assertEqual(starts.dtype, torch.int32)
        self.assertEqual(starts.tolist(), [0] * 9)
        # Image rows see keys to the image end, text rows to themselves,
        # and the two padded rows read only key 0.
        self.assertEqual(ends.tolist(), [3, 5, 5, 6, 1, 1, 2, 0, 0])

    def test_sliding_layer_keeps_its_left_bound(self):
        starts, ends = self._backend()._image_window_bounds(
            _decoder_layer(2), num_q_rows=7, unsupported=False
        )
        self.assertEqual(starts.tolist(), [1, 2, 3, 4, 0, 0, 0])
        self.assertEqual(ends.tolist(), [3, 5, 5, 6, 1, 1, 2])

    def test_bounds_are_memoized_per_window(self):
        backend = self._backend()
        first = backend._image_window_bounds(_decoder_layer(2), 7, False)
        self.assertIs(backend._image_window_bounds(_decoder_layer(2), 7, False), first)
        self.assertIsNot(
            backend._image_window_bounds(_decoder_layer(-1), 7, False), first
        )

    def test_unsupported_or_no_ranges_stay_causal(self):
        self.assertIsNone(
            self._backend()._image_window_bounds(_decoder_layer(-1), 7, True)
        )
        encoder = SimpleNamespace(
            attn_type=AttentionType.ENCODER_ONLY, sliding_window_size=-1
        )
        self.assertIsNone(self._backend()._image_window_bounds(encoder, 7, False))


def _image(*offsets):
    return SimpleNamespace(is_image=lambda: True, offsets=list(offsets))


def _gemma3_batch(lengths, prefixes, mm_items):
    return SimpleNamespace(
        extend_seq_lens_cpu=lengths,
        extend_prefix_lens_cpu=prefixes,
        mm_inputs=[
            None if items is None else SimpleNamespace(mm_items=items)
            for items in mm_items
        ],
    )


class TestGemma3ImageTokenRanges(CustomTestCase):
    build = staticmethod(Gemma3ForConditionalGeneration._build_image_token_ranges)

    def test_absolute_ranges_across_requests_and_a_cached_prefix(self):
        # Request 0: text only. Request 1: 2 cached tokens, extend abs 2..7,
        # image at abs 3..5. Request 2: images at abs 0..1 and 3..3.
        batch = _gemma3_batch(
            lengths=[2, 6, 4],
            prefixes=[0, 2, 0],
            mm_items=[None, [_image((3, 5))], [_image((0, 1), (3, 3))]],
        )
        ranges = self.build(batch)
        self.assertEqual(ranges.dtype, torch.int32)
        self.assertEqual(
            ranges.tolist(),
            [[-1, -1]] * 3
            + [[3, 5]] * 3
            + [[-1, -1]] * 2
            + [[0, 1]] * 2
            + [[-1, -1], [3, 3]],
        )

    def test_split_and_cached_images_stay_causal(self):
        # One image straddles the cached prefix, one runs past this chunk,
        # and one lies wholly in the cached prefix.
        batch = _gemma3_batch(
            lengths=[4], prefixes=[4], mm_items=[[_image((0, 2), (3, 5), (7, 9))]]
        )
        self.assertIsNone(self.build(batch))

    def test_non_image_items_are_ignored(self):
        audio = SimpleNamespace(is_image=lambda: False, offsets=[(0, 1)])
        self.assertIsNone(self.build(_gemma3_batch([2], [0], [[audio]])))


if __name__ == "__main__":
    unittest.main()
