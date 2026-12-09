"""Bidirectional image masks from per-token image ranges (Gemma 3 / Gemma 4).

Covers how Gemma 3 builds the ranges, the FA backend's causal
fallback when a prefill cannot take an FA4 mask_mod, and trtllm_mha's
per-token K/V window bounds. CPU-only.

    python -m pytest test/registered/unit/layers/attention/test_image_token_range_masks.py -v
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention import flashattention_backend
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.layers.attention.tbo_backend import TboAttnBackend
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.layers.attention.trtllm_mha_backend import (
    TRTLLMHAAttnBackend,
    TRTLLMMHAMetadata,
)
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import gemma3_mm
from sglang.srt.models.gemma3_mm import Gemma3ForConditionalGeneration
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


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
        image_mask_sliding_layers_only=False,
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

    def test_sliding_layers_only_keeps_full_attention_layers_causal(self):
        # Gemma 4: HF keeps image attention causal on full-attention layers.
        backend = _fa_backend()
        backend.forward_metadata.image_mask_sliding_layers_only = True
        ranges = backend.forward_metadata.image_token_ranges
        sliding = SimpleNamespace(sliding_window_size=1023)
        with patch.object(flashattention_backend.logger, "warning_once") as warn:
            self.assertIsNone(self._ranges(backend))
            warn.assert_not_called()
        self.assertIs(self._ranges(backend, layer=sliding), ranges)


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


def _causal(length, prefix):
    return torch.ones(length, prefix + length, dtype=torch.bool).tril(diagonal=prefix)


class TestGemma3TritonImageMask(CustomTestCase):
    build = staticmethod(Gemma3ForConditionalGeneration._build_triton_image_mask)

    def _masks(self, batch):
        flat, indptr = self.build(batch, "cpu", torch.bool)
        self.assertEqual(indptr.dtype, torch.int32)
        masks = []
        for i, (length, prefix) in enumerate(
            zip(batch.extend_seq_lens_cpu, batch.extend_prefix_lens_cpu)
        ):
            masks.append(
                flat[indptr[i] : indptr[i + 1]].view(length, prefix + length)
            )
        return masks

    def test_whole_images_are_bidirectional(self):
        # Request 0: text only. Request 1: 2 cached tokens, image at abs 3..5.
        batch = _gemma3_batch(
            lengths=[2, 6], prefixes=[0, 2], mm_items=[None, [_image((3, 5))]]
        )
        text, image = self._masks(batch)
        self.assertTrue(torch.equal(text, _causal(2, 0)))
        expected = _causal(6, 2)
        expected[1:4, 3:6] = True
        self.assertTrue(torch.equal(image, expected))

    def test_split_and_cached_images_stay_causal(self):
        # Same batch as the range-path test: one image straddles the cached
        # prefix, one runs past this chunk, one lies wholly in the prefix.
        # Both paths keep all of them causal.
        batch = _gemma3_batch(
            lengths=[4], prefixes=[4], mm_items=[[_image((0, 2), (3, 5), (7, 9))]]
        )
        (mask,) = self._masks(batch)
        self.assertTrue(torch.equal(mask, _causal(4, 4)))
        self.assertIsNone(Gemma3ForConditionalGeneration._build_image_token_ranges(batch))

    def test_first_chunk_of_a_split_image_stays_causal(self):
        # The chunk holds abs 0..3 of an image at abs 1..6: query 1 must not
        # read key 3 (it did when only the image start was checked).
        batch = _gemma3_batch(lengths=[4], prefixes=[0], mm_items=[[_image((1, 6))]])
        (mask,) = self._masks(batch)
        self.assertTrue(torch.equal(mask, _causal(4, 0)))


def _tbo(primary):
    backend = TboAttnBackend.__new__(TboAttnBackend)
    backend.primary = primary
    backend.children = []
    return backend


class TestGemma3MasksResolveThroughTbo(CustomTestCase):
    """Under two-batch overlap get_attn_backend() is the TBO wrapper; the
    mask goes to the primary backend that runs the EXTEND."""

    def _prepare(self, attn_backend):
        batch = _gemma3_batch(lengths=[4], prefixes=[0], mm_items=[[_image((1, 2))]])
        batch.forward_mode = ForwardMode.EXTEND
        with patch.object(gemma3_mm, "get_attn_backend", return_value=attn_backend):
            Gemma3ForConditionalGeneration.prepare_attn_masks(
                Gemma3ForConditionalGeneration,
                batch,
                torch.zeros(4, dtype=torch.int64),
                mask_dtype=torch.bool,
            )

    def test_range_backend_behind_tbo_gets_the_ranges(self):
        primary = TRTLLMHAAttnBackend.__new__(TRTLLMHAAttnBackend)
        primary.supports_image_token_ranges = True
        primary.forward_metadata = SimpleNamespace(image_token_ranges=None)
        self._prepare(_tbo(primary))
        self.assertEqual(
            primary.forward_metadata.image_token_ranges.tolist(),
            [[-1, -1], [1, 2], [1, 2], [-1, -1]],
        )

    def test_fa4_behind_tbo_gets_the_ranges(self):
        primary = FlashAttentionBackend.__new__(FlashAttentionBackend)
        primary.fa_impl_ver = 4
        primary.forward_metadata = SimpleNamespace(image_token_ranges=None)
        self._prepare(_tbo(primary))
        self.assertIsNotNone(primary.forward_metadata.image_token_ranges)

    def test_triton_behind_tbo_gets_the_dense_mask(self):
        primary = TritonAttnBackend.__new__(TritonAttnBackend)
        primary.forward_metadata = SimpleNamespace(custom_mask=None, mask_indptr=None)
        self._prepare(_tbo(primary))
        expected = _causal(4, 0)
        expected[1:3, 1:3] = True
        self.assertTrue(
            torch.equal(primary.forward_metadata.custom_mask, expected.flatten())
        )
        self.assertEqual(primary.forward_metadata.mask_indptr.tolist(), [0, 16])


if __name__ == "__main__":
    unittest.main()
