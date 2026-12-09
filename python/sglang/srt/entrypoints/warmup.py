from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, List, Optional

import numpy as np
import tqdm

from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
from sglang.srt.entrypoints.warmups.unlimited_ocr_v2 import unlimited_ocr_v2_warmup
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.runtime_context import get_exec, get_schedule

if TYPE_CHECKING:
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

logger = logging.getLogger(__file__)

_warmup_registry = {"unlimited_ocr_v2": unlimited_ocr_v2_warmup}
# Warmups that only send generate requests, which Rust-server mode runs through
# its listener (`rust_server.warmups`); the others need the TokenizerManager.
_rust_server_warmups = set()


def warmup(name: str, *, rust_server: bool = False):
    def decorator(fn):
        _warmup_registry[name] = fn
        if rust_server:
            _rust_server_warmups.add(name)
        else:
            _rust_server_warmups.discard(name)
        return fn

    return decorator


FA4_UPSTREAM_PREFILL_WARMUP = "fa4_upstream_prefill"


def server_warmup_names(warmups: Optional[str]) -> List[str]:
    """--warmups as a list, plus the warmups the configuration implies.

    With SGLANG_FA4_IMPL=upstream and an fa4 text attention backend, the
    flash-attn-4 package JIT-compiles a kernel the first time it meets a new
    variant; fa4_upstream_prefill makes the server meet the prefill variants
    before it accepts requests (their binaries then persist in the package's
    JIT cache).
    """
    names = warmups.split(",") if warmups is not None else []
    kernel = get_exec().kernel
    uses_fa4 = "fa4" in (kernel.attention_backend, kernel.prefill_attention_backend)
    if (
        uses_fa4
        and envs.SGLANG_FA4_IMPL.get() == "upstream"
        and FA4_UPSTREAM_PREFILL_WARMUP not in names
    ):
        names.append(FA4_UPSTREAM_PREFILL_WARMUP)
    return names


async def execute_warmups(
    disaggregation_mode: str,
    warmup_names: List[str],
    tokenizer_manager: TokenizerManager,
):
    for warmup_name in warmup_names:
        if warmup_name not in _warmup_registry:
            logger.warning(f"Could not find custom warmup {warmup_name}")
            continue
        logger.info(f"Running warmup {warmup_name}")
        await _warmup_registry[warmup_name](disaggregation_mode, tokenizer_manager)


@warmup("whisper_autodetect")
async def whisper_autodetect(
    disaggregation_mode: str, tokenizer_manager: TokenizerManager
):
    """Pre-compile the xgrammar FSM for both Whisper auto-detect regexes.

    The first request that uses each structured-generation regex incurs a
    ~15-20s compilation cost. xgrammar caches compiled grammars by the
    exact regex string, so we warm both the notimestamps and timestamps
    variants here — otherwise the first ``language=None +
    timestamp_granularities`` request would still pay the full spike.
    """
    # A short silent audio encoded as base64 WAV (0.1s, 16kHz, mono) —
    # soundfile produces the WAV header + PCM data from a list of floats.
    import base64
    import io

    import soundfile as sf

    from sglang.srt.entrypoints.openai.transcription_adapters.whisper import (
        FUSED_AUTODETECT_FLAG,
        WHISPER_AUTODETECT_REGEX,
        WHISPER_AUTODETECT_TS_REGEX,
    )

    sr, dur = 16000, 0.1
    n = int(sr * dur)
    buf = io.BytesIO()
    sf.write(buf, [0.0] * n, sr, format="WAV")
    audio_b64 = base64.b64encode(buf.getvalue()).decode()
    audio_data_uri = f"data:audio/wav;base64,{audio_b64}"

    for variant_name, regex in (
        ("notimestamps", WHISPER_AUTODETECT_REGEX),
        ("timestamps", WHISPER_AUTODETECT_TS_REGEX),
    ):
        logger.info(
            "Compiling Whisper auto-detect regex FSM (%s, one-time, ~15-20s)...",
            variant_name,
        )
        req = GenerateReqInput(
            text="",
            audio_data=audio_data_uri,
            sampling_params={
                "max_new_tokens": 4,
                "temperature": 0,
                "regex": regex,
                "skip_special_tokens": False,
                "spaces_between_special_tokens": False,
                FUSED_AUTODETECT_FLAG: True,
            },
            modalities=["audio"],
        )
        # PD prefill servers assert req.bootstrap_room is not None in the
        # default follow_bootstrap_room scheduler; the fake values match
        # what the voice_chat warmup uses for the same reason.
        if disaggregation_mode != "null":
            req.bootstrap_room = 0
            req.bootstrap_host = FAKE_BOOTSTRAP_HOST
        # Drain the generator so the FSM is fully installed and any
        # downstream exception surfaces instead of being swallowed after
        # the first yield.
        async for _ in tokenizer_manager.generate_request(req, None):
            pass
    logger.info("Whisper auto-detect regex FSMs compiled.")


@warmup("voice_chat", rust_server=True)
async def voice_chat(disaggregation_mode: str, tokenizer_manager: TokenizerManager):
    # this warms up the fused_moe triton kernels and caches them
    # if we don't do this we break real time inference for voice chat
    for i in tqdm.trange(1, 512):
        size = i * 4
        generate_req_input = GenerateReqInput(
            input_ids=(np.random.randint(2**16, size=[size])).tolist(),
            sampling_params={
                "max_new_tokens": 30,
                "temperature": 0.8,
                "stop_token_ids": [1],
                "min_p": 0.0,
            },
        )
        if disaggregation_mode != "null":
            generate_req_input.bootstrap_room = 0
            generate_req_input.bootstrap_host = FAKE_BOOTSTRAP_HOST

        await tokenizer_manager.generate_request(generate_req_input, None).__anext__()


@warmup("prefill_shapes", rust_server=True)
async def prefill_shapes(disaggregation_mode: str, tokenizer_manager: TokenizerManager):
    """Warmup Triton kernels across a wide range of prefill seq_lens (up to 32K).

    Uses power-of-2 sizes plus intermediate points to cover the shape space
    that fused_moe, attention extend, and other Triton kernels may encounter.
    """
    page_size = 64
    sizes = set()
    base = 64
    while base <= 32768:
        sizes.add(base)
        mid = base * 3 // 2
        mid = (mid + page_size - 1) // page_size * page_size
        if mid <= 32768:
            sizes.add(mid)
        base *= 2
    sizes = sorted(sizes)

    for size in tqdm.tqdm(sizes, desc="Warmup prefill shapes (up to 32K)"):
        generate_req_input = GenerateReqInput(
            input_ids=(np.random.randint(2**16, size=[size])).tolist(),
            sampling_params={
                "max_new_tokens": 1,
                "temperature": 0.0,
            },
        )
        if disaggregation_mode != "null":
            generate_req_input.bootstrap_room = 0
            generate_req_input.bootstrap_host = FAKE_BOOTSTRAP_HOST

        await tokenizer_manager.generate_request(generate_req_input, None).__anext__()


@warmup(FA4_UPSTREAM_PREFILL_WARMUP)
async def fa4_upstream_prefill(
    disaggregation_mode: str, tokenizer_manager: TokenizerManager
):
    """Run the prefill shapes whose FA4 kernel variants serving can reach.

    flash-attn-4 picks a kernel configuration from the batch (request count,
    longest request, total tokens), and some model paths only run for large
    eager extend batches (e.g. the DeepSeek MLA MHA prefill above the
    prefill CUDA-graph size). Each step sends n concurrent prompts that fill
    a quarter, half or all of one prefill chunk. A final prompt of two full
    chunks runs its second chunk eagerly with the first as cached prefix
    (DeepSeek's chunked-prefix MHA: causal attention with LSE plus
    non-causal attention over the prefix). The variants that serving with
    long prompts reaches are then compiled here, not on the request path.
    """
    chunk = get_schedule().chunked_prefill_size
    if chunk is None or chunk <= 0:
        chunk = get_schedule().max_prefill_tokens
    # The request validator checks max_req_input_len (which leaves room for
    # output tokens), so clip to it; max_req_len alone overshoots.
    max_len = tokenizer_manager.max_req_len - 2
    if tokenizer_manager.max_req_input_len is not None:
        max_len = min(max_len, tokenizer_manager.max_req_input_len - 1)
    vocab = max(2, min(tokenizer_manager.model_config.vocab_size, 2**15))
    rng = np.random.default_rng(0)

    async def run(lengths):
        async def one(length):
            req = GenerateReqInput(
                input_ids=rng.integers(1, vocab, size=length).tolist(),
                sampling_params={"max_new_tokens": 1, "temperature": 0.0},
            )
            if disaggregation_mode != "null":
                req.bootstrap_room = 0
                req.bootstrap_host = FAKE_BOOTSTRAP_HOST
            await tokenizer_manager.generate_request(req, None).__anext__()

        await asyncio.gather(*(one(n) for n in lengths))

    steps = []
    for total in (chunk // 4, chunk // 2, chunk):
        for n in (1, 2, 4):
            length = min(total // n, max_len)
            if length >= 16:
                steps.append([length] * n)
    if min(2 * chunk, max_len) > chunk:
        steps.append([min(2 * chunk, max_len)])
    for lengths in tqdm.tqdm(steps, desc="Warmup FA4 upstream prefill"):
        await run(lengths)
