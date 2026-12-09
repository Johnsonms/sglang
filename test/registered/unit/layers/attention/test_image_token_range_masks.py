"""trtllm_mha bidirectional image attention from per-token image ranges.

Gemma 3 installs forward_metadata.image_token_ranges on every prefill
backend whose supports_image_masks() is true; trtllm_mha turns them into
per-token K/V windows for trtllm-gen. CPU-only.

    python -m pytest test/registered/unit/layers/attention/test_image_token_range_masks.py -v
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.tbo_backend import TboAttnBackend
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
        backend = self._backend()
        backend.forward_metadata.image_token_ranges = None
        self.assertIsNone(backend._image_window_bounds(_decoder_layer(-1), 7, False))

    def test_gemma3_ranges_for_cached_and_chunk_cut_images(self):
        # Request 0: 4 cached tokens, extend abs 4..7; a radix hit cut its
        # image at abs 2..5, so rows 4..5 see keys to 5 (2..3 are cached).
        # Request 1: first chunk abs 0..3 of an image at abs 2..6; its later
        # keys are not computed yet, so it stays causal.
        batch = SimpleNamespace(
            extend_seq_lens_cpu=[4, 4],
            extend_prefix_lens_cpu=[4, 0],
            mm_inputs=[
                SimpleNamespace(mm_items=[_image((2, 5))]),
                SimpleNamespace(mm_items=[_image((2, 6))]),
            ],
        )
        ranges = Gemma3ForConditionalGeneration._build_image_token_ranges(
            forward_batch=batch, device="cpu"
        )
        backend = _trtllm_backend(
            cu_seqlens_q=[0, 4, 8], cache_seqlens=[8, 4], ranges=ranges.tolist()
        )
        starts, ends = backend._image_window_bounds(
            _decoder_layer(-1), num_q_rows=8, unsupported=False
        )
        self.assertEqual(starts.tolist(), [0] * 8)
        self.assertEqual(ends.tolist(), [5, 5, 6, 7, 0, 1, 2, 3])


def _image(*offsets):
    return SimpleNamespace(is_image=lambda: True, offsets=list(offsets))


def _trtllm_prefill(use_fmha_v2):
    backend = TRTLLMHAAttnBackend.__new__(TRTLLMHAAttnBackend)
    backend.use_fmha_v2 = use_fmha_v2
    backend.forward_metadata = TRTLLMMHAMetadata()
    return backend


def _tbo(primary):
    backend = TboAttnBackend.__new__(TboAttnBackend)
    backend.primary = primary
    backend.children = []
    return backend


class TestTrtllmTakesImageMasks(CustomTestCase):
    """trtllm-gen answers supports_image_masks(), so Gemma 3 installs the
    ranges and the prefill CUDA graph runner keeps image prefills eager;
    the causal-only fmha_v2 prefill (SM90/SM120) answers no."""

    def _prepare(self, attn_backend):
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            extend_seq_lens_cpu=[4],
            extend_prefix_lens_cpu=[0],
            mm_inputs=[SimpleNamespace(mm_items=[_image((1, 2))])],
        )
        with (
            patch.object(gemma3_mm, "get_attn_backend", return_value=attn_backend),
            patch.object(gemma3_mm, "is_cuda", return_value=True),
        ):
            Gemma3ForConditionalGeneration.prepare_attn_masks(
                Gemma3ForConditionalGeneration.__new__(Gemma3ForConditionalGeneration),
                forward_batch=batch,
                input_ids=torch.zeros(4, dtype=torch.int64),
                mask_dtype=torch.bool,
            )

    @staticmethod
    def _runner_keeps_image_prefill_eager(attn_backend):
        # The question PrefillCudaGraphRunner.__init__ asks of the prefill
        # backend before allowing multimodal batches onto full graphs.
        prefill_backend = getattr(attn_backend, "prefill_backend", attn_backend)
        return getattr(prefill_backend, "supports_image_masks", lambda: False)()

    def test_trtllm_gen_prefill_gets_the_ranges(self):
        for wrap in (False, True):
            with self.subTest(tbo=wrap):
                trtllm = _trtllm_prefill(use_fmha_v2=False)
                backend = _tbo(trtllm) if wrap else trtllm
                self.assertTrue(self._runner_keeps_image_prefill_eager(backend))
                self._prepare(backend)
                self.assertEqual(
                    trtllm.forward_metadata.image_token_ranges.tolist(),
                    [[-1, -1], [1, 2], [1, 2], [-1, -1]],
                )

    def test_fmha_v2_prefill_stays_causal(self):
        trtllm = _trtllm_prefill(use_fmha_v2=True)
        self.assertFalse(self._runner_keeps_image_prefill_eager(trtllm))
        self._prepare(trtllm)
        self.assertIsNone(trtllm.forward_metadata.image_token_ranges)


if __name__ == "__main__":
    unittest.main()
