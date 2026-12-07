# sparse_mla_qhead_tile from upstream flash_attn/cute/config.py (cee70605), the only symbol
# the 1-CTA MLA kernel needs from that module.


def sparse_mla_qhead_tile(qhead_per_kvhead: int, min_tile: int = 128) -> int:
    """Rows one token's Q heads occupy in a sparse-MLA tile: the real head count padded to
    ``min_tile`` (128 in the 2CTA forward and the generic dQ/dQv, 64 in the backward, the
    1CTA forward and the 64-row dQ/dQv) or to 128 when it exceeds it."""
    assert 0 < qhead_per_kvhead <= 128, (
        f"sparse MLA: MQA with 1 to 128 heads, got {qhead_per_kvhead}"
    )
    return min_tile if qhead_per_kvhead <= min_tile else 128
