"""Read-side cost of the protections, measured on the dequantization step of one large layer.

    none        plain dequantization
    constant    the constant bits of every scale are forced to their known value before use:
                one AND and one OR per scale (masks are per tensor)
    tmr         NVFP4 only: the tensor scale is read from three copies by bitwise majority
    ceiling     every scale is compared with the largest fault-free scale of the tensor and replaced
                by the median scale when it is out of range or NaN (with tmr for NVFP4)
    clamp       every dequantized weight goes through nan_to_num and a clamp to the layer range

Our dequantization is plain PyTorch, not a fused FP4/INT4 kernel, so the numbers are relative
costs on this implementation. In a fused kernel the constant mask is applied per scale load
(one scale per 16-128 weights) while the clamp is applied per weight.
"""

import time

import torch

from .formats import int4, mxfp4, nvfp4


def _time(fn, reps, device):
    for _ in range(3):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps * 1e3


def _masks(words, width):
    """AND/OR masks that force the constant bits of `words` (int tensor) to their value."""
    and_m, or_m = (1 << width) - 1, 0
    for b in range(width):
        bits = (words >> b) & 1
        if int(bits.min()) == int(bits.max()):
            and_m &= ~(1 << b)
            or_m |= int(bits.max()) << b
    return and_m, or_m


def _ceil(s, hi, med):
    return torch.where((s >= 0) & (s <= hi), s, med)


def _clamp(v, lo, hi):
    return torch.nan_to_num(v, nan=0.0).clamp_(lo, hi)


@torch.no_grad()
def benchmark(device=None, out_f=4096, in_f=4096, reps=50, dtype=torch.float16, seed=0):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    w = (torch.randn(out_f, in_f, device=device) * 0.02).to(dtype)
    lo, hi = float(w.min()), float(w.max())
    rows = []

    def same(f, g):  # forcing constant bits must not change a fault-free tensor
        x, y = f(), g()
        assert torch.equal(x.view(torch.int16), y.view(torch.int16)) if x.element_size() == 2 \
            else torch.equal(x, y), "constant-bit mask changed fault-free weights"

    def add(fmt, mode, ms, base):
        rows.append({"format": fmt, "mode": mode, "ms": round(ms, 4),
                     "overhead_pct": round(100 * (ms / base - 1), 1), "device": device,
                     "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
                     "shape": f"{out_f}x{in_f}"})

    # MXFP4
    codes, scales = mxfp4.quantize(w)
    a, o = _masks(scales.to(torch.int16), 8)
    f_none = lambda: mxfp4.dequantize(codes, scales, dtype)
    f_const = lambda: mxfp4.dequantize(codes, (scales & a) | o, dtype)
    top, med = scales.max(), scales.median()
    f_ceil = lambda: mxfp4.dequantize(codes, _ceil(scales, top, med), dtype)
    same(f_none, f_ceil)
    f_clamp = lambda: _clamp(mxfp4.dequantize(codes, scales, dtype), lo, hi)
    same(f_none, f_const)
    base = _time(f_none, reps, device)
    add("mxfp4", "none", base, base)
    add("mxfp4", "constant", _time(f_const, reps, device), base)
    add("mxfp4", "ceiling", _time(f_ceil, reps, device), base)
    add("mxfp4", "clamp", _time(f_clamp, reps, device), base)

    # NVFP4
    codes, sc, s_dec = nvfp4.quantize(w)
    a, o = _masks(sc.to(torch.int16), 8)
    copies = torch.stack([s_dec, s_dec, s_dec]).view(torch.int32)

    def tmr():
        x, y, z = copies
        return ((x & y) | (x & z) | (y & z)).view(torch.float32)

    f_none = lambda: nvfp4.dequantize(codes, sc, s_dec, dtype)
    f_const = lambda: nvfp4.dequantize(codes, (sc & a) | o, tmr(), dtype)
    # fault-free codes are positive, so comparing raw E4M3 codes is comparing the scales
    # (0x7F = NaN and every negative code are larger than the largest fault-free code)
    top_n, med_n = sc.max(), sc.median()
    f_ceil = lambda: nvfp4.dequantize(codes, _ceil(sc, top_n, med_n), tmr(), dtype)
    same(f_none, f_ceil)
    f_clamp = lambda: _clamp(nvfp4.dequantize(codes, sc, s_dec, dtype), lo, hi)
    same(f_none, f_const)
    base = _time(f_none, reps, device)
    add("nvfp4", "none", base, base)
    add("nvfp4", "constant+tmr", _time(f_const, reps, device), base)
    add("nvfp4", "ceiling+tmr", _time(f_ceil, reps, device), base)
    add("nvfp4", "clamp", _time(f_clamp, reps, device), base)

    # INT4 (group 128, FP16 scale)
    qw, scl, qz, g_idx = int4.quantize_rtn(w)
    s16 = scl.view(torch.int16)
    a, o = _masks(s16.to(torch.int32) & 0xFFFF, 16)
    a16 = torch.tensor(a - (1 << 16) if a >= 1 << 15 else a, dtype=torch.int16, device=device)
    o16 = torch.tensor(o - (1 << 16) if o >= 1 << 15 else o, dtype=torch.int16, device=device)
    f_none = lambda: int4.dequantize(qw, scl, qz, g_idx, 1, dtype)
    f_const = lambda: int4.dequantize(qw, ((s16 & a16) | o16).view(torch.float16), qz, g_idx,
                                      1, dtype)
    top_i, med_i = scl.max(), scl.median()
    f_ceil = lambda: int4.dequantize(qw, _ceil(scl, top_i, med_i), qz, g_idx, 1, dtype)
    same(f_none, f_ceil)
    f_clamp = lambda: _clamp(int4.dequantize(qw, scl, qz, g_idx, 1, dtype), lo, hi)
    same(f_none, f_const)
    base = _time(f_none, reps, device)
    add("int4", "none", base, base)
    add("int4", "constant", _time(f_const, reps, device), base)
    add("int4", "ceiling", _time(f_ceil, reps, device), base)
    add("int4", "clamp", _time(f_clamp, reps, device), base)
    return rows
