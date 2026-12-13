# Upstream provenance

This directory is a copy of `flash_attn/cute` (FlashAttention-4, CuTe DSL) from
https://github.com/Dao-AILab/flash-attention.

| | |
|---|---|
| Upstream tag | `fa4-v4.0.0.beta43` |
| Upstream commit | `c3d14b2d2a112236824c13106848dbfb73d10087` |
| Previous base | `fc8cbad6b6b90220cf6ef8121c29e299a3ba7d9a` (2026-06-10, one commit after `fa4-v4.0.0.beta17`), never synced before |

## What is copied

40 of the 58 upstream `.py` files: the 29 that SGLang already had plus 11 that
`interface.py` needs for its forward imports to resolve (`config.py`, `compat.py`,
the decode and 1-CTA MLA kernels, `flash_bwd_preprocess.py` for the `PackGQA`
enum, ...).
Not copied because nothing imports them: `autotune.py`, `bench_utils.py`,
`benchmark.py`, `benchmark_flash_attention_fp8.py`, `blockscaled_utils.py`,
`compute_block_sparsity.py`, `sm90_config_search.py`, `cache_utils.py`.
Not copied because SGLang is forward-only (see the lazy import in `interface.py`):
`flash_bwd.py`, `flash_bwd_sm90.py`, `flash_bwd_sm100.py`, `flash_bwd_sm120.py`,
`flash_bwd_postprocess.py`, `flash_bwd_mla_sm100.py`,
`flash_bwd_mla_dq_dqv_sm100.py`, `flash_bwd_mla_dq_dqv_sm100_h64.py`,
`flash_bwd_mla_dk_sm100.py`, `bwd_accum_tile.py`.
`sm100_hd256_2cta_fmha_forward.py` is gone because upstream deleted it (hd256 is
served by the generic SM100 forward).

The only edit to the copied files is the import path:

```
sed -E 's/^(\s*)(from|import) flash_attn\.cute\b/\1\2 sglang.kernels.ops.attention.flash_attn.cute/'
```

Reversing that `sed` on a copied file gives the upstream bytes. Any other
difference is a local change and is listed below.

## SGLang-only files

`shearing_bias.py`, `cu_blocks_kernels.py`, `batch_invariance.py`,
`flash_fwd_sm100_bias_decode.py`, `shear_bias_workspace.py`.

## Local changes to copied files

12 copied `.py` files and `pyproject.toml` differ from upstream beyond the import path.
Lines are counted with `diff` against the upstream file after the `sed` above.

| File | Lines + / - | Change | Why |
|---|---|---|---|
| `interface.py` | 161 / 31 | (1) `get_jit_cache` comes from `sglang.kernels.jit.cute_aot_cache` instead of `cache_utils.py`. (2) The 11 backward kernel names resolve on first use (`_LazyBackward`). (3) Batch-invariant mode: the flag goes into the compile key and to the generic SM100 forward; the selector is asked for the standard kernel (no SwapAB), for no 2CTA in the generic forward, and for the 2CTA MLA kernel. (4) `mValue` is passed to the 2CTA MLA kernel at compile and at call. (5) SM90: split-KV, head_dim 512, FP8 e4m3 K/V with FP16 / BF16 Q, optional PDL for the combine kernel | (1) Compiled kernels go to SGLang's persistent JIT cache (`SGLANG_CUTE_AOT_CACHE_DIR`). (2) The backward files are not vendored; a backward call raises `ImportError`. (3) Deterministic inference, see below. (4) A kernel loaded from the persistent cache needs every argument. (5) SM90 features upstream lacks |
| `flash_fwd_mla_sm100.py` | 34 / 6 | `forward_gqa` entry and optional `mValue` argument: P @ V reads a value tensor separate from the score latent | `flash_attn_gqa_512` (hd512 GQA with K != V); upstream has hd512 only with K = V |
| `block_info.py`, `flash_fwd_sm100.py` | 7 / 0, 3 / 0 | `BlockInfo.batch_invariant` and the constructor argument that carries it | Deterministic inference |
| `flash_fwd_sm90.py` | 842 / 100 | SM90 forward: split-KV with FP32 partials, head_dim 512 (two MMA warpgroups along N), FP8 e4m3 K/V staged and cast in the kernel for head_dim 256 / 512 | Upstream SM90 has one split, head_dim up to 256, one dtype for q, k, v |
| `flash_fwd.py` | 76 / 26 | Base class support for the SM90 split-KV epilogue and the FP8 K/V staging | as above |
| `config.py` | 64 / 7 | SM90: automatic split count with a conservative decode policy, head_dim 512 tile, FP8 K/V path; SM90 split-KV rejects block sparsity, `seqlen_k_per_split` and caller-built scheduler metadata | as above |
| `flash_fwd_combine.py` | 9 / 2 | `use_pdl` argument around the two `griddepcontrol_wait` calls | Devices without programmatic dependent launch |
| `block_sparse_utils.py` | 35 / 2 | Mask-only block lists (no full-block list) in the SM90 sub-block sparse forward | Upstream needs a full-block list |
| `pack_gqa.py` | 30 / 0 | `store_O_splitkv`: packed-GQA store of the FP32 partial output of one split | SM90 split-KV |
| `named_barrier.py`, `utils.py` | 9 / 0, 30 / 0 | Barriers and the e4m3 to FP16 conversion for the SM90 FP8 K/V path | SM90 FP8 K/V |
| `pyproject.toml` | 3 / 3 | Dependency pins are SGLang's (`nvidia-cutlass-dsl[cu13]==4.8.0`, `quack-kernels==0.6.5`, `apache-tvm-ffi>=0.1.11,<0.2`) | Upstream only gives lower bounds (4.6.2 / 0.5.3); SGLang tests one pinned set |

### Batch-invariant mode

Deterministic inference (`set_batch_invariant`) needs the bits of a query row to depend on
that row and its keys only. On this base three selector choices break that, and the mode
turns each of them off:

- SwapAB decode kernel for single-row decode (rounds differently from the standard kernel);
- 2CTA to 1CTA switch of the head_dim 256 forward past one wave of SMs;
- 2CTA to 1CTA switch of the MLA kernels past one wave of SMs.

Not covered by the mode: an explicit config, `FLASH_ATTENTION_MLA_1CTA`, MLA with FP8 inputs,
descales or an explicit split (1CTA only), and automatic split counts (the count follows the
batch; SGLang uses one split in deterministic mode). Test:
`test_flash_attention_4_batch_invariance.py`.

## Changes outside the copied files

In `flash_attention_v4.py` (the SGLang wrapper), not in this directory: `rel_bias` is served
through `score_mod` / `aux_tensors`; an FP32 `out` is filled by a cast; MXFP8 block scales and
pre-sheared bias raise; split decode calls that SwapAB cannot serve pass
`disable_scheduler_metadata`.
