"""Caller for exl3_moe_wide: sorts the routed rows by expert and runs one layer in one launch. See doc/moe_wide.md."""
import numpy as np
import torch

import exl3_moe_wide_ext

WIDTHS = (2, 3, 4, 5, 6, 7, 8, 10)      # half-bit units: 1 to 4 bpw in half steps, and 5
GATED_SOFTCAP = 5                       # activation code of exl3_moe in ExLlamaV3 v1.7.5


def width_table(groups):
    """[(gate/up half-bits, down half-bits, experts), ...] in expert order -> int32 [2, E]"""
    t = np.concatenate([np.tile(np.array([[g], [d]], np.int32), (1, n)) for g, d, n in groups], 1)
    if not np.isin(t, WIDTHS).all():
        raise ValueError(f"unsupported width in {groups}; supported half-bit units: {WIDTHS}")
    return t


def make_scratch(groups, rows, H, I, device):
    """sg, su, ig, iu. rows is the most rows one expert may receive, so use the largest chunk size."""
    return [torch.empty((groups, rows, n), dtype=torch.float16, device=device) for n in (H, H, I, I)]


def forward(x, ids, weights, tables, widths, scratch, gate_cap, up_cap, act=GATED_SOFTCAP):
    """x [T, H] fp16, ids [T, k] int64, weights [T, k] fp16 -> [T, H] fp32

    tables: nine int64 [E] device tensors of pointers: gate, up, down, each as (trellis, suh, svh).
    widths: width_table() result, same expert order as the tables.
    """
    T, k = ids.shape
    E = widths.shape[1]
    if x.shape[0] != T or weights.shape != ids.shape:
        raise ValueError("x, ids and weights disagree on the number of rows")
    if widths.shape[0] != 2 or not np.isin(widths, WIDTHS).all():
        raise ValueError("widths must come from width_table()")
    out = torch.zeros((T, x.shape[1]), dtype=torch.float32, device=x.device)
    if T == 0:
        return out
    flat = ids.reshape(-1)
    order = flat.argsort()
    count = torch.bincount(flat, minlength=E).cpu().numpy()             # raises on a negative id
    if len(count) != E or int(count.max()) > scratch[0].shape[1]:
        raise ValueError(f"expert id outside 0..{E - 1}, or one expert has more rows than the scratch ({int(count.max())})")
    table = np.empty((5, E), np.int32)
    table[0] = count
    table[1] = np.cumsum(count) - count
    table[2:4] = widths
    table[4] = np.argsort(-count, kind="stable")                         # busiest expert first
    exl3_moe_wide_ext.exl3_moe_wide(
        x, out, order.div(k, rounding_mode="floor"), weights.reshape(-1)[order], tables, torch.from_numpy(table).to(x.device),
        int((count > 0).sum()), int(count.max()), int(flat.numel()), *scratch, act, float(gate_cap), float(up_cap))
    return out
