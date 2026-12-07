"""Upstream FlashAttention-4 1-CTA MLA forward (split-KV) and the modules it imports.

Every file except forward.py and config.py is a verbatim copy of
Dao-AILab/flash-attention cee70605 flash_attn/cute/<file> with only the import
paths rewritten, so it can be diffed against upstream and replaced wholesale.
They are kept apart from the patched FA4 copy one directory up, whose shared
modules have older, incompatible APIs.
"""
