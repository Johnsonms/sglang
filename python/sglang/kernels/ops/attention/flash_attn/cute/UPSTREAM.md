# Upstream provenance

This directory is a modified copy of `flash_attn/cute` (FlashAttention-4, CuTe DSL)
from https://github.com/Dao-AILab/flash-attention. `README.md`, `LICENSE` and
`AUTHORS` are upstream's. This file records which upstream commit the copy is based
on and what differs from it, so that upstream fixes can be ported and a later sync
knows what has to be kept.

Update this file in the same PR that changes a file here or ports an upstream change.

## Base

| | |
|---|---|
| Upstream commit | `fc8cbad6b6b90220cf6ef8121c29e299a3ba7d9a` (2026-06-10, "Fix SM100 FP8 fwd with cutlass-dsl >=4.5.2 (MmaF8F6F4Op) (#2640)"), one commit after tag `fa4-v4.0.0.beta17` |
| Came in with | #31681 (merged 2026-07-20) at `python/sglang/jit_kernel/flash_attn/cute`; moved here by #32045 |
| Synced since | never |
| Checked against | SGLang main `fc621a0fe9`, upstream main `0ec99dcc0c` (2026-12-12; 151 commits in `flash_attn/cute` after the base) |

How the base was found: the import did not record a commit. The imported tree was
compared with every upstream main commit that touches `flash_attn/cute`, after
bringing both sides to one format (`ruff format`, import paths mapped to
`flash_attn.cute`). The difference is smallest at `fc8cbad6b6`. The imported
`blackwell_helpers.py` contains that commit's change, and the imported
`tile_scheduler.py` does not contain the next upstream change to the directory
(`7052e21259`, 2026-06-16), so no other commit fits. `pyproject.toml` came in
identical to upstream's at that commit.

## Files

Compared with the base, formatting and import paths ignored:

- **Unchanged (12):** `ampere_helpers.py`, `block_sparsity.py`, `copy_utils.py`,
  `cute_dsl_ptxas.py`, `fa_logging.py`, `fast_math.py`, `mma_sm100_desc.py`,
  `pack_gqa.py`, `pipeline.py`, `seqlen_info.py`, `tile_scheduler.py`,
  `topk_gather_kv.py`. Only `fa_logging.py` and `fast_math.py` are byte-identical;
  the others were reformatted.
- **Modified (18):** see the table below.
- **SGLang-only (4):** `shearing_bias.py`, `cu_blocks_kernels.py` (#31681),
  `batch_invariance.py` (#33417), `flash_fwd_sm100_bias_decode.py` (#50523).
- **Upstream files at the base that are not here (17):** the backward pass was not
  imported (`flash_bwd*.py`, `sm100_hd256_2cta_fmha_backward*.py`; 9 files). Removed
  after the import: `barrier.py`, `compute_block_sparsity.py` (#32636),
  `bench_utils.py`, `benchmark.py`, `benchmark_flash_attention_fp8.py`,
  `sm90_config_search.py` (#32788), `flash_fwd_sm120.py` (#32991), `cache_utils.py`
  (#33911).
- **Not Python:** `.flake8`, `LICENSE`, `MANIFEST.in`, `README.md` are unchanged;
  `AUTHORS` differs by a final newline; `pyproject.toml` has edited dependency pins
  (#34372, #40709) and is not used by the SGLang build.

## Local changes

Class: **general** = not specific to SGLang, could go upstream; **SGLang-only** =
should stay in SGLang; **upstream has it** = upstream main now does the same thing in
another form (commit given), so a sync replaces the local version.

Present when the copy came in (#31681):

| ID | Change | Class |
|---|---|---|
| A1 | Backward pass removed from `interface.py` | SGLang-only |
| A2 | Relative position bias ("sheared bias") in the SM90 and SM100 forward kernels | SGLang-only |
| A3 | MXFP8 block-scaled Q/K and V dequant on SM100 (`sfq`, `sfk`, `sfv`) | upstream has it: `dba62ef0f0` #3018, `69384e9c2e` #3019, `698323347c` #3020 (different API) |
| A4 | Split-KV on SM90 | general |
| A5 | PDL made optional in the split-KV combine kernel | general |
| A6 | Learnable sink with a fully masked row in `Softmax.finalize` | upstream has it: `62892fe4a7` #2768 |
| A7 | `q_descale` / `k_descale` / `v_descale` on `flash_attn_varlen_func` | upstream has it: `9985a28e7b` #3027 (typed `scales`) |

Added in SGLang since:

| ID | Change | PR | Class |
|---|---|---|---|
| B1 | Split-KV kept for paged KV with `head_dim != head_dim_v` and one Q stage | #32118 | unclear (upstream reworked this code) |
| B2 | Batch-invariant mode | #33417 | SGLang-only |
| B3 | No split-KV when `qv` is given | #33661 | unclear (upstream reworked this code) |
| B4 | QuACK packed-subtraction API update | #40709 | upstream has it: `145b101005` #2787 (same change) |
| B5 | SM12x: bridge to `kernels/ops/attention/fa4_sm120`, cached fast paths | #32991, #53621, #53660 | SGLang-only |
| B6 | Public `out=` argument | #32991 | general (upstream PR 3224, open) |
| B7 | SM90 sub-block sparse attention: mask-only block lists, 64x64 tile | #34680 | general; the tile choice upstream has: `d9c4d15f5c` #2903 |
| B8 | SGLang persistent JIT cache instead of `cache_utils.py` | #33911, #42926 | SGLang-only |
| B9 | SM103 `tcgen05.ld.red` row max in the softmax | #41344 | upstream has it: `af0496749b` #2696 |
| B10 | MLA kernel with a separate value tensor (`forward_gqa`) | #42239 | SGLang-only |
| B11 | hd256 forward reads the actual Q strides | #42239 | upstream has it: `46b2ae3256` #2670 |
| B12 | Sheared-bias workspace per CUDA stream, pre-sheared bias, fp32 output | #33000, #51297, #51926 | SGLang-only |
| B13 | SM90 head_dim 512, SM90 decode split heuristic | #42019 | general |
| B14 | Window bound 0 is not "unbounded"; paged-KV loader covers a partial row wave | #42019, #35757 | upstream has it: `d8dbfad57d` #2624, `69e1bcbe77` #2745 |
| B15 | In-file MLA test and benchmark moved to `test/` | #45112 | SGLang-only |
| B16 | Arch dispatch from env vars removed | #48399 | SGLang-only |
| B17 | SM90 FP8 e4m3 K/V with in-kernel dequant for head_dim 256 / 512 | #46965 | general |
| B18 | Hooks for the relative-bias decode kernel | #50523 | SGLang-only |

Formatting and import-path rewrites (#31681, #31666, #32045, #47990) touch every
file and are not listed per file.

| Modified file | Items |
|---|---|
| `__init__.py` | B12 |
| `blackwell_helpers.py` | A3 |
| `block_info.py` | A2, B2 |
| `block_sparse_utils.py` | A4, B7 |
| `cute_dsl_utils.py` | A3, B18 |
| `flash_fwd.py` | A4, B17 |
| `flash_fwd_combine.py` | A5 |
| `flash_fwd_mla_sm100.py` | B8, B10, B15 |
| `flash_fwd_sm100.py` | A2, A3, B2, B9, B18 |
| `flash_fwd_sm90.py` | A2, A4, B13, B17 |
| `interface.py` | A1-A5, A7, B1-B3, B5-B9, B12-B14, B16-B18 |
| `mask.py` | B5 |
| `named_barrier.py` | A3, B17 |
| `paged_kv.py` | A3, B13, B14 |
| `sm100_hd256_2cta_fmha_forward.py` | A2 (rejects bias), B11 |
| `softmax.py` | A6, B9 |
| `testing.py` | A2 |
| `utils.py` | A3, B4, B17 |

## Upstream fixes after the base

No upstream commit after the base has been ported as such. The "upstream has it"
rows above are local changes that upstream also made, independently and (except B4)
in a different form. List ported fixes here with the upstream commit and the SGLang
PR.

| Upstream commit | SGLang PR |
|---|---|
| (none yet) | |
