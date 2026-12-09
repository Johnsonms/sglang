import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers.models.gemma3.modeling_gemma3 import get_block_sequence_ids_for_mask

from sglang.srt.layers.attention import flashattention_backend
from sglang.srt.layers.attention.flashattention_backend import (
    FlashAttentionBackend,
    FlashAttentionMetadata,
)
from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
from sglang.srt.layers.attention.tbo_backend import TboAttnBackend
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import gemma3_mm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

Gemma3 = gemma3_mm.Gemma3ForConditionalGeneration


class _OwnKernelBuild(FlashAttentionBackend):
    pass


REQUESTS = [
    dict(prefix=0, length=30, images=[(4, 11), (15, 24)]),
    dict(prefix=8, length=16, images=[(2, 5), (10, 19)]),
    dict(prefix=0, length=12, images=None),
    dict(prefix=6, length=10, images=[(3, 9)]),
]


def _image_item(spans):
    return SimpleNamespace(is_image=lambda: True, offsets=spans)


def _forward_batch():
    return SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        batch_size=len(REQUESTS),
        extend_seq_lens_cpu=[r["length"] for r in REQUESTS],
        extend_prefix_lens_cpu=[r["prefix"] for r in REQUESTS],
        mm_inputs=[
            None
            if r["images"] is None
            else SimpleNamespace(mm_items=[_image_item(r["images"])])
            for r in REQUESTS
        ],
    )


def _hf_allowed(total, images):
    token_type_ids = torch.zeros(1, total, dtype=torch.long)
    for begin, end in images or []:
        token_type_ids[0, begin : end + 1] = 1
    block = get_block_sequence_ids_for_mask(token_type_ids)[0]
    q = torch.arange(total)[:, None]
    k = torch.arange(total)[None, :]
    same_image = (block[:, None] >= 0) & (block[:, None] == block[None, :])
    return (k <= q) | same_image


def _ranges_allowed(ranges, prefix, length):
    q = torch.arange(prefix, prefix + length)[:, None]
    k = torch.arange(prefix + length)[None, :]
    begin, end = ranges[:, 0:1], ranges[:, 1:2]
    in_image = (begin >= 0) & (k >= begin) & (k <= end)
    return (k <= q) | in_image


class TestGemma3ImageTokenRanges(CustomTestCase):
    def test_ranges_reproduce_the_reference_image_mask(self):
        ranges = Gemma3._build_image_token_ranges(
            forward_batch=_forward_batch(), device="cpu"
        )
        self.assertEqual(ranges.shape, (sum(r["length"] for r in REQUESTS), 2))
        offset = 0
        for r in REQUESTS:
            rows = ranges[offset : offset + r["length"]]
            offset += r["length"]
            ours = _ranges_allowed(rows, r["prefix"], r["length"])
            # Includes an image cut by the cached prefix (the last request):
            # its tail rows see the whole image, cached keys included.
            ref = _hf_allowed(r["prefix"] + r["length"], r["images"])[r["prefix"] :]
            self.assertTrue(torch.equal(ours, ref), r)

    def test_flash_attention_prefill_gets_the_image_ranges(self):
        bf16, fp8 = torch.bfloat16, torch.float8_e4m3fn
        base = FlashAttentionBackend
        cases = (
            (base, False, 3, False, False, bf16, (9, 0), True),
            (base, True, 3, False, False, bf16, (9, 0), True),
            (base, False, 3, False, False, bf16, (8, 0), False),
            (base, False, 3, False, False, fp8, (9, 0), False),
            (base, False, 3, False, True, bf16, (9, 0), False),
            (_OwnKernelBuild, False, 3, False, False, bf16, (9, 0), False),
            (base, False, 3, True, False, bf16, (9, 0), True),
            (base, False, 4, False, False, fp8, (10, 0), True),
        )
        for cls, wrap, ver, upgrades, mla, kv_dtype, capability, expects in cases:
            with self.subTest(
                cls=cls.__name__,
                hybrid=wrap,
                ver=ver,
                upgrades=upgrades,
                mla=mla,
                kv_dtype=kv_dtype,
                capability=capability,
            ):
                fa = cls.__new__(cls)
                fa.forward_metadata = FlashAttentionMetadata()
                fa.fa_impl_ver = ver
                fa.fa3_upgrades_to_fa4 = upgrades
                fa.use_mla = mla
                fa.kv_cache_dtype = kv_dtype
                backend = fa
                if wrap:
                    backend = HybridAttnBackend.__new__(HybridAttnBackend)
                    backend.prefill_backend = fa
                with (
                    patch.object(gemma3_mm, "get_attn_backend", return_value=backend),
                    patch.object(gemma3_mm, "is_cuda", return_value=True),
                    patch.object(
                        flashattention_backend,
                        "get_device_capability",
                        return_value=capability,
                    ),
                ):
                    Gemma3.prepare_attn_masks(
                        Gemma3.__new__(Gemma3),
                        forward_batch=_forward_batch(),
                        input_ids=torch.zeros(1, dtype=torch.long),
                        mask_dtype=torch.bool,
                    )
                if not expects:
                    self.assertIsNone(fa.forward_metadata.image_token_ranges)
                    continue
                self.assertIsNotNone(fa.forward_metadata.image_token_ranges)
                expected = Gemma3._build_image_token_ranges(
                    forward_batch=_forward_batch(), device="cpu"
                )
                torch.testing.assert_close(
                    fa.forward_metadata.image_token_ranges, expected
                )

    def test_fa3_backend_loads_fa4_when_a_call_needs_it(self):
        fa3 = (lambda *a, **k: "fa3_varlen", lambda *a, **k: "fa3_kvcache")
        fa4 = (lambda *a, **k: "fa4_varlen", lambda *a, **k: "fa4_kvcache", None)
        backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
        backend.fa_impl_ver = 3
        backend._fa_kernels = {3: fa3}
        with (
            patch.object(
                flashattention_backend, "_load_fa4_kernels", return_value=fa4
            ) as load,
            patch.object(
                flashattention_backend, "get_device_capability", return_value=(9, 0)
            ),
        ):
            self.assertEqual(backend.flash_attn_with_kvcache(ver=4), "fa4_kvcache")
            self.assertEqual(backend.flash_attn_varlen_func(ver=4), "fa4_varlen")
            self.assertEqual(backend.flash_attn_with_kvcache(ver=3), "fa3_kvcache")
        load.assert_called_once()


def _batch(lengths, prefixes, mm_items):
    return SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        batch_size=len(lengths),
        extend_seq_lens_cpu=lengths,
        extend_prefix_lens_cpu=prefixes,
        extend_seq_lens=torch.tensor(lengths),
        extend_prefix_lens=torch.tensor(prefixes),
        mm_inputs=[
            None if items is None else SimpleNamespace(mm_items=items)
            for items in mm_items
        ],
    )


def _causal(length, prefix):
    return torch.ones(length, prefix + length, dtype=torch.bool).tril(diagonal=prefix)


def _triton_backend():
    backend = TritonAttnBackend.__new__(TritonAttnBackend)
    backend.forward_metadata = SimpleNamespace(custom_mask=None, mask_indptr=None)
    return backend


def _prepare(attn_backend, batch):
    with patch.object(gemma3_mm, "get_attn_backend", return_value=attn_backend):
        Gemma3.prepare_attn_masks(
            Gemma3.__new__(Gemma3),
            forward_batch=batch,
            input_ids=torch.zeros(1, dtype=torch.long),
            mask_dtype=torch.bool,
        )


class TestGemma3TritonImageMask(CustomTestCase):
    def _masks(self, batch):
        backend = _triton_backend()
        _prepare(backend, batch)
        flat = backend.forward_metadata.custom_mask
        indptr = backend.forward_metadata.mask_indptr
        return [
            flat[indptr[i] : indptr[i + 1]].view(length, prefix + length)
            for i, (length, prefix) in enumerate(
                zip(batch.extend_seq_lens_cpu, batch.extend_prefix_lens_cpu)
            )
        ]

    def test_dense_mask_matches_the_reference_for_whole_images(self):
        batch = _batch(
            [r["length"] for r in REQUESTS],
            [r["prefix"] for r in REQUESTS],
            [
                None if r["images"] is None else [_image_item(r["images"])]
                for r in REQUESTS
            ],
        )
        for r, mask in zip(REQUESTS, self._masks(batch)):
            ref = _hf_allowed(r["prefix"] + r["length"], r["images"])[r["prefix"] :]
            self.assertTrue(torch.equal(mask, ref), r)

    def test_prefix_cut_image_is_bidirectional_chunk_cut_stays_causal(self):
        # Extend abs 4..7. One image lies wholly in the cached prefix (0..2),
        # one is cut only by the cached prefix (3..5): a radix hit inside it,
        # whose tail rows 4..5 must see keys 3..5 as on the cold prefill.
        # One runs past this chunk (7..9) and stays causal. The range path
        # agrees.
        batch = _batch([4], [4], [[_image_item([(0, 2), (3, 5), (7, 9)])]])
        (mask,) = self._masks(batch)
        expected = _causal(4, 4)
        expected[0:2, 3:6] = True
        self.assertTrue(torch.equal(mask, expected))
        ranges = Gemma3._build_image_token_ranges(forward_batch=batch, device="cpu")
        self.assertEqual(ranges.tolist(), [[3, 5], [3, 5], [-1, -1], [-1, -1]])
        self.assertTrue(torch.equal(_ranges_allowed(ranges, 4, 4), expected))

    def test_image_cut_by_prefix_and_chunk_end_stays_causal(self):
        # Extend abs 4..7 inside an image at abs 2..9: its last keys are not
        # computed yet, so no row may look past itself.
        batch = _batch([4], [4], [[_image_item([(2, 9)])]])
        (mask,) = self._masks(batch)
        self.assertTrue(torch.equal(mask, _causal(4, 4)))
        ranges = Gemma3._build_image_token_ranges(forward_batch=batch, device="cpu")
        self.assertEqual(ranges.tolist(), [[-1, -1]] * 4)

    def test_first_chunk_of_a_split_image_stays_causal(self):
        # The chunk holds abs 0..3 of an image at abs 1..6: query 1 must not
        # read key 3 (it did when only the image start was checked).
        batch = _batch([4], [0], [[_image_item([(1, 6)])]])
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

    def _batch(self):
        return _batch([4], [0], [[_image_item([(1, 2)])]])

    def test_triton_behind_tbo_gets_the_dense_mask(self):
        primary = _triton_backend()
        _prepare(_tbo(primary), self._batch())
        expected = _causal(4, 0)
        expected[1:3, 1:3] = True
        self.assertTrue(
            torch.equal(primary.forward_metadata.custom_mask, expected.flatten())
        )
        self.assertEqual(primary.forward_metadata.mask_indptr.tolist(), [0, 16])

    def test_flash_attention_behind_tbo_gets_the_ranges(self):
        primary = FlashAttentionBackend.__new__(FlashAttentionBackend)
        primary.forward_metadata = FlashAttentionMetadata()
        primary.fa_impl_ver = 4
        primary.fa3_upgrades_to_fa4 = False
        with patch.object(gemma3_mm, "is_cuda", return_value=True):
            _prepare(_tbo(primary), self._batch())
        self.assertEqual(
            primary.forward_metadata.image_token_ranges.tolist(),
            [[-1, -1], [1, 2], [1, 2], [-1, -1]],
        )


if __name__ == "__main__":
    unittest.main()
