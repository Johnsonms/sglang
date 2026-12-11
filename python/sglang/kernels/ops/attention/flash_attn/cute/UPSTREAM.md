# Provenance of this vendored FlashAttention-4 tree

This directory is a modified copy of `flash_attn/cute/` from
[Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention).

- **Upstream base:** `fc8cbad6b6b90220cf6ef8121c29e299a3ba7d9a` (2026-06-10,
  "Fix SM100 FP8 fwd with cutlass-dsl >=4.5.2 (MmaF8F6F4Op)", Dao-AILab/flash-attention#2640).
  This is the closest upstream commit, inferred by minimum normalized diff (below).
- **Vendored in:** sgl-project/sglang#31681 (2026-07-20). No later upstream sync was
  found; later changes were made directly in this copy.
- **How the base was found:** this tree and its #31681 snapshot were each compared
  with every upstream commit touching `flash_attn/cute/` (2026-02 to 2026-10 for
  the snapshot, 2026-04 to 2026-12 for this tree),
  after the same normalization on both sides (package prefix rewritten to
  `flash_attn.cute`, unused imports dropped, isort + ruff format; counts here
  used ruff 0.17.2 and isort 7.0.0, and other versions give slightly different
  counts). Only `.py` files were compared. For both,
  `fc8cbad6` has the fewest changed lines; its parent and child differ by +4 and
  +20 lines. In this tree, each shared file is at its minimum at `fc8cbad6`, except
  `flash_fwd_mla_sm100.py` (trimmed locally, see below) and `flash_fwd_sm90.py`
  (4 lines from its minimum).

TODO: replace this copy with the `flash-attn-4` package, keeping the SGLang-only
kernels outside the FA tree (suggested by this note; no tracking issue found as
of 2026-12-10). Until then, keep shared files as close to upstream as possible
and record new local changes here. sgl-project/sglang#54052 reports upstream fixes that the
vendored flash_attn copies are missing.

The lists below cover `.py` files. Non-Python files are listed at the end.

## SGLang-only files (not in upstream at the base)

- `batch_invariance.py`: batch-invariant split/tile policy for deterministic inference.
- `cu_blocks_kernels.py`: cu_seqlens to per-block index kernel used by `interface.py`.
- `flash_fwd_sm100_bias_decode.py`: SM100 relative-bias decode kernel (Inkling 2).
- `shearing_bias.py`: sheared relative-bias workspace and kernels (Inkling).

`sm100_hd256_2cta_fmha_forward.py` was upstream at the base; upstream removed it
later and serves hd256 from the generic SM100 kernel.

## Shared files that differ from the base

Changed lines (about; see the tool versions above) are counted after the
normalization above; formatting-only differences from a different formatter are
noted as such. 17 of the 30 shared files (those with absolute package imports)
also carry a local import-path change, `flash_attn.cute` rewritten to
`sglang.kernels.ops.attention.flash_attn.cute`, which the counts leave out.

- `__init__.py` (2): exports `clear_shear_bias_workspace`.
- `blackwell_helpers.py` (142): split-arrive helpers for the bias and FP8 paths.
- `block_info.py` (57): `batch_invariant` flag and left/right n-block bounds.
- `block_sparse_utils.py` (178): split-KV aware block counts and ranges.
- `block_sparsity.py` (39): split-KV block-sparse tensors.
- `cute_dsl_utils.py` (16): configurable stride alignment (UE8M0 scale tensors).
- `flash_fwd.py` (206): split-KV in the SM80 forward.
- `flash_fwd_combine.py` (13): PDL wait made optional (`use_pdl`).
- `flash_fwd_mla_sm100.py` (856): about 790 lines removed by a local cleanup,
  plus strided inputs and stream-last argument order.
- `flash_fwd_sm100.py` (2452): relative / sheared bias, FP8 and batch-invariant paths.
- `flash_fwd_sm90.py` (1814): bias, split-KV and FP8 KV-cache dequant (hd256 / hd512).
- `interface.py` (2662): bias, split-KV, FP8, per-layer overrides, SM12x dispatch,
  persistent JIT cache and the call paths of all of the above.
- `mask.py` (9): `enable_r2p_optimization` switch.
- `named_barrier.py` (11): barriers for SM90 FP8 KV dequant.
- `paged_kv.py` (138): zero-size page tables and SM90 paged-KV fixes.
- `sm100_hd256_2cta_fmha_forward.py` (68): bias arguments accepted and rejected;
  strided inputs.
- `softmax.py` (29): sink handling for fully masked split rows; external row max.
- `testing.py` (47): fake-mode helpers.
- `utils.py` (162): FP8 e4m3 helpers and misc.
- `mma_sm100_desc.py`, `pack_gqa.py`, `tile_scheduler.py`: formatting only.

Identical to the base after normalization: `ampere_helpers.py`, `copy_utils.py`,
`cute_dsl_ptxas.py`, `fa_logging.py`, `fast_math.py`, `pipeline.py`,
`seqlen_info.py`, `topk_gather_kv.py`.

Upstream `.py` files at the base that are not vendored: the backward kernels
(`flash_bwd.py`, `flash_bwd_postprocess.py`, `flash_bwd_preprocess.py`,
`flash_bwd_sm90.py`, `flash_bwd_sm100.py`, `flash_bwd_sm120.py`,
`sm100_hd256_2cta_fmha_backward*.py`), `flash_fwd_sm120.py` (SGLang keeps its own
SM12x kernels elsewhere), `barrier.py`, `cache_utils.py` (upstream's JIT cache;
`interface.py` uses SGLang's `sglang.kernels.jit.cute_aot_cache` instead),
`sm90_config_search.py`,
`compute_block_sparsity.py`, `benchmark.py`, `benchmark_flash_attention_fp8.py` and
`bench_utils.py`.

## Non-Python files

- `pyproject.toml`: dependency pins changed from the base:
  in `dependencies`, `nvidia-cutlass-dsl>=4.5.2` to
  `nvidia-cutlass-dsl[cu13]==4.8.0` and `quack-kernels>=0.5.0` to
  `quack-kernels==0.6.5`; in the `cu13` extra,
  `nvidia-cutlass-dsl[cu13]>=4.5.2` to `nvidia-cutlass-dsl[cu13]==4.8.0`.
- `AUTHORS`: a final newline added; no other change.
- `LICENSE`, `README.md`, `.flake8`, `MANIFEST.in`: identical to the base.
