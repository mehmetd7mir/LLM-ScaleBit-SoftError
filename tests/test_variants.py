"""Double-bit faults, clamp guard, model-wide constant bits, and the protection logic of the
runner."""

import pandas as pd
import pytest
import torch

from scalebit.analysis import _protect, fit_with_variant, variant_of
from scalebit.formats import make_format
from scalebit.run import Config, Experiment

DTYPES = [torch.float16, torch.bfloat16]


def linear(out_f=64, in_f=256, dtype=torch.float16, seed=0, scale=0.02):
    torch.manual_seed(seed)
    lin = torch.nn.Linear(in_f, out_f, bias=False)
    lin.weight.data = (torch.randn(out_f, in_f) * scale).to(dtype)
    return lin


def same_bits(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


@pytest.mark.parametrize("name", ["fp", "int4_rtn", "mxfp4", "nvfp4"])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("clamp", [False, True])
def test_double_flip_restore_exact(name, dtype, clamp):
    lin = linear(dtype=dtype)
    f = make_format(name, dtype)
    f.prepare(None, [("m.q_proj", lin)])
    if clamp:
        f.enable_clamp()
    before, fp0 = lin.weight.data.clone(), f.fingerprint()
    for cls, width in f.classes.items():
        n = f.field_counts(cls)[0]
        for field in sorted({0, n // 2, n - 1}):
            for b in range(width):
                b2 = b - 1 if b > 0 else (1 if width > 1 else None)
                h = f.flip(0, cls, field, b, extra=() if b2 is None else (b2,))
                f.restore(h)
                assert same_bits(lin.weight.data, before), (cls, field, b)
    assert f.fingerprint() == fp0


def test_double_flip_equals_two_single_flips():
    lin = linear()
    f = make_format("int4_rtn", torch.float16)
    f.prepare(None, [("m.q_proj", lin)])
    h1 = f.flip(0, "scale", 5, 14)
    h2 = f.flip(0, "scale", 5, 13)
    two = lin.weight.data.clone()
    f.restore(h2)
    f.restore(h1)
    h = f.flip(0, "scale", 5, 14, extra=(13,))
    assert same_bits(lin.weight.data, two)
    f.restore(h)


@pytest.mark.parametrize("name,cls,bit", [("int4_rtn", "scale", 14), ("mxfp4", "scale", 7),
                                          ("nvfp4", "tensor_scale", 30), ("fp", "exponent", 4),
                                          ("nvfp4", "scale", 6)])
def test_clamp_bounds_weights(name, cls, bit):
    lin = linear()
    f = make_format(name, torch.float16)
    f.prepare(None, [("m.q_proj", lin)])
    lo, hi = float(lin.weight.data.min()), float(lin.weight.data.max())
    f.enable_clamp()
    before = lin.weight.data.clone()
    for field in range(min(8, f.field_counts(cls)[0])):
        h = f.flip(0, cls, field, bit)
        w = lin.weight.data
        assert torch.isfinite(w).all()
        assert float(w.min()) >= lo and float(w.max()) <= hi
        f.restore(h)
    assert same_bits(lin.weight.data, before)


def test_clamp_off_lets_mxfp4_msb_through():
    lin = linear()
    f = make_format("mxfp4", torch.float16)
    f.prepare(None, [("m.q_proj", lin)])
    h = f.flip(0, "scale", 0, 7)
    assert not torch.isfinite(lin.weight.data).all()
    f.restore(h)


def test_tensor_scale_constant_bits_checked_across_layers():
    f = make_format("nvfp4", torch.float16)
    layers = [(f"m.{i}.q_proj", linear(seed=i, scale=0.02 * (1 + i / 10))) for i in range(4)]
    f.prepare(None, layers)
    assert f.model_wide_classes() == ["tensor_scale"]
    const = f.constant_bits(["scale", "tensor_scale"])["tensor_scale"]
    assert len(const) == 4 and all(c == const[0] for c in const)
    assert const[0].get(31) == 0               # positive
    assert const[0].get(30) == 0               # |s_dec| < 2, so the exponent MSB is 0
    words = [int(f.stored_words(l, "tensor_scale")) for l in f.layers]
    for b, v in const[0].items():
        assert all((w >> b) & 1 == v for w in words)


def _experiment(fmt_name, protection="none", fault="single", n_layers=2):
    cfg = Config(model_id="x/tiny", fmt=fmt_name, task="mmlu", results_root="/tmp/unused",
                 protection=protection, fault=fault)
    ex = Experiment.__new__(Experiment)
    ex.cfg = cfg
    ex.fmt = make_format(fmt_name, torch.float16)
    ex.fmt.prepare(None, [(f"m.{i}.q_proj", linear(seed=i)) for i in range(n_layers)])
    ex.const = ex.fmt.constant_bits(list(ex.fmt.metadata_classes))
    return ex


def test_fault_bits_and_protection():
    ex = _experiment("mxfp4", protection="constant", fault="double")
    assert ex.fault_bits("scale", 7) == [7, 6]
    assert ex.fault_bits("scale", 0) == [0, 1]
    # small weights: E8M0 bits 7, 6, ... are constant (0 / 1 pattern of a negative exponent)
    fixed = ex.const["scale"][0]
    live = ex.surviving_bits(0, "scale", [7, 6])
    assert live == [b for b in (7, 6) if b not in fixed]
    assert 7 in fixed and 7 not in live
    ex2 = _experiment("nvfp4", protection="constant+tmr", fault="double")
    assert ex2.surviving_bits(0, "tensor_scale", [30, 29]) == []
    ex3 = _experiment("nvfp4", protection="none", fault="double")
    assert ex3.surviving_bits(0, "tensor_scale", [30, 29]) == [30, 29]


def test_variant_dirs(tmp_path):
    base = Config(model_id="a/M", fmt="mxfp4", task="mmlu", results_root=str(tmp_path))
    assert base.out_dir().endswith("M/mmlu/mxfp4_fp16")
    c = Config(model_id="a/M", fmt="mxfp4", task="mmlu", results_root=str(tmp_path),
               protection="constant+tmr", fault="double")
    assert c.out_dir().endswith("mxfp4_fp16_constant_tmr_2bit")
    assert c.positions("scale", 8) == list(range(8))
    c.bits = {"scale": [7, 6, 99]}
    assert c.positions("scale", 8) == [7, 6] and c.positions("element", 4) == [0, 1, 2, 3]
    assert variant_of({"protection": "clamp"}) == "clamp"
    assert variant_of({"protection": "constant+tmr", "fault": "double"}) == "constant_tmr_2bit"
    assert variant_of({}) == "base"


def test_protect_skips_double_trials_and_applies_tmr():
    df = pd.DataFrame({"bit_class": ["scale", "scale", "tensor_scale"], "layer": [0, 0, 1],
                       "bit": [7, 7, 30], "bit2": [None, 6, None],
                       "outcome": ["visible", "visible", "visible"]})
    const = {"scale": [{"7": 0}, {}]}
    assert list(_protect(df, const).outcome) == ["masked", "visible", "visible"]
    assert list(_protect(df, const, tmr=True).outcome) == ["masked", "visible", "masked"]


def test_fit_with_variant_replaces_only_covered_positions():
    rows = []
    for v, cls, b, avf in [("base", "element", 0, 0.0), ("base", "scale", 7, 1.0),
                           ("base", "scale", 6, 0.5), ("clamp", "scale", 7, 0.0)]:
        rows.append({"model": "m", "task": "t", "format": "mxfp4", "dtype": "float16",
                     "variant": v, "class": cls, "bit": b, "n": 100, "fail": int(100 * avf),
                     "sdc": 0, "visible": int(100 * avf), "benign": 0, "avf": avf,
                     "avf_lo": avf, "avf_hi": avf, "role": "x",
                     "fields_per_weight": 1.0 if cls == "element" else 1 / 32,
                     "metadata": cls != "element"})
    f = fit_with_variant(pd.DataFrame(rows), "clamp").iloc[0]
    assert f.variant == "clamp"
    assert abs(f.fit - 0.5 / 32) < 1e-12      # bit 7 now 0, bit 6 keeps its base AVF


def test_overhead_benchmark_masks_are_lossless():
    from scalebit.overhead import benchmark
    for dtype in (torch.float16, torch.float32):
        rows = benchmark(device="cpu", out_f=64, in_f=256, reps=1, dtype=dtype)
        assert {r["mode"] for r in rows} == {"none", "constant", "constant+tmr", "clamp",
                                              "ceiling", "ceiling+tmr"}
