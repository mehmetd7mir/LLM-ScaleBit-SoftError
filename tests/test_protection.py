"""Our two protections: the ceiling guard on the scales and the NVFP4 safe codes."""

import os

import pandas as pd
import pytest
import torch

from scalebit import run
from scalebit.bits import e4m3_decode
from scalebit.formats import make_format, nvfp4

from test_end_to_end import fake_task, tiny_model
from test_variants import linear, same_bits


@pytest.mark.parametrize("name,cls", [("fp", "exponent"), ("int4_rtn", "scale"),
                                      ("mxfp4", "scale"), ("nvfp4", "scale"),
                                      ("nvfp4_safe", "scale")])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_ceiling(name, cls, dtype):
    lin = linear(dtype=dtype)
    f = make_format(name, dtype)
    f.prepare(None, [("m.q_proj", lin)])
    f.enable_ceiling()
    before, fp0 = lin.weight.data.clone(), f.fingerprint()
    top = float(before.abs().max())
    n = f.field_counts(cls)[0]
    for field in range(0, n, max(1, n // 40)):
        for b in range(f.classes[cls]):
            h = f.flip(0, cls, field, b)
            w = lin.weight.data
            assert torch.isfinite(w).all(), (field, b)
            # a replaced scale is at most the layer's largest, so a weight grows at most from
            # its code's share to that scale times the largest code (6 in FP4, 8 in INT4)
            assert float(w.abs().max()) <= top * 2, (field, b)
            f.restore(h)
            assert same_bits(lin.weight.data, before)
    assert f.fingerprint() == fp0


@pytest.mark.parametrize("name", ["int4_rtn", "mxfp4", "nvfp4", "nvfp4_safe"])
def test_ceiling_leaves_fault_free_weights_alone(name):
    lin = linear()
    f = make_format(name, torch.float16)
    f.prepare(None, [("m.q_proj", lin)])
    before = lin.weight.data.clone()
    f.enable_ceiling()
    for field in range(16):  # an element flip recomputes its block through the guard
        f.restore(f.flip(0, "element", field, 0))
    cls = "element"
    h = f.flip(0, cls, 3, 3)
    changed = (lin.weight.data != before).sum()
    f.restore(h)
    assert changed <= 1 and same_bits(lin.weight.data, before)


def test_ceiling_fixes_a_flip_to_nan():
    lin = linear()
    f = make_format("nvfp4", torch.float16)
    f.prepare(None, [("m.q_proj", lin)])
    f.layers[0].store["scales"][0, 0] = 0x5F
    h = f.flip(0, "scale", 0, 5)
    assert torch.isnan(lin.weight.data[0, :16]).all()
    f.restore(h)
    f.enable_ceiling()
    h = f.flip(0, "scale", 0, 5)
    assert h["new_value"] == "nan" and torch.isfinite(lin.weight.data).all()
    f.restore(h)


@pytest.mark.parametrize("name,bit", [("int4_rtn", 15), ("nvfp4", 7)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_ceiling_undoes_a_scale_sign_flip(name, bit, dtype):
    """A flipped sign bit of a scale is undone exactly: the weights are the fault-free ones."""
    lin = linear(dtype=dtype)
    f = make_format(name, dtype)
    f.prepare(None, [("m.q_proj", lin)])
    f.enable_ceiling()
    before = lin.weight.data.clone()
    for field in range(0, f.field_counts("scale")[0], 7):
        h = f.flip(0, "scale", field, bit)
        assert same_bits(lin.weight.data, before), field
        f.restore(h)


@pytest.mark.parametrize("scale", [1e-4, 0.02, 3.0])
def test_safe_codes_never_one_flip_from_nan(scale):
    w = linear(out_f=256, in_f=512, dtype=torch.float32, scale=scale).weight.data
    w[0, :16] = 0  # an all-zero block
    w[3, 5] = 40 * scale  # an outlier: the scales spread over many codes
    codes, scales, s_dec = nvfp4.quantize(w, safe=True)
    for b in range(8):
        assert not torch.isnan(e4m3_decode(scales ^ (1 << b))).any()
    assert int(scales.max()) == 0x7C
    plain = nvfp4.quantize(w)
    err = lambda q: float((nvfp4.dequantize(*q, torch.float32) - w).norm() / w.norm())
    assert err((codes, scales, s_dec)) < err(plain) * 1.05
    assert (plain[1] == 0x5F).any()  # the test tensor does contain codes one flip from NaN


def test_safe_code_list():
    assert set(nvfp4.NAN_NEIGHBOURS) == {0x3F, 0x5F, 0x6F, 0x77, 0x7B, 0x7D, 0x7E}
    v = e4m3_decode(torch.tensor(nvfp4.SAFE_CODES, dtype=torch.uint8))
    assert (v[1:] > v[:-1]).all() and float(v[-1]) == nvfp4.SAFE_MAX
    x = torch.tensor([0.0, 30.0, 120.0, 384.0, 29.9])
    assert e4m3_decode(nvfp4.encode_safe(x)).tolist() == [0.0, 28.0, 112.0, 384.0, 28.0]


def test_nan_site_pairs_plain_and_safe(tmp_path, monkeypatch):
    model = {}

    def load(model_id, dtype):
        model["m"] = tiny_model()
        return model["m"], None
    monkeypatch.setattr(run, "load_model", load)
    monkeypatch.setattr(run, "make_task", lambda *a, **k: fake_task())
    got = {}
    for fmt in ("nvfp4", "nvfp4_safe"):
        cfg = run.Config(model_id="test/tiny", fmt=fmt, task="mmlu", dtype="float32",
                         results_root=str(tmp_path), trials_per_bit=20, trials_override={},
                         classes=["scale"], site="nan")
        ex = run.Experiment(cfg).setup()
        ex.golden()
        ex.run()
        assert ex.complete() and ex.dir.endswith(f"{fmt}_fp32_nan")
        got[fmt] = pd.read_csv(os.path.join(ex.dir, "trials_scale.csv"))
    a, b = got["nvfp4"], got["nvfp4_safe"]
    k = ["t", "bit", "layer", "field"]
    assert a[k].values.tolist() == b[k].values.tolist()
    assert (a.outcome == "visible").all() and a.new_value.isna().all()  # "nan" in the CSV
    assert not (b.outcome == "visible").any() and b.new_value.notna().all()


def test_ceiling_run_and_package(tmp_path, monkeypatch):
    from scalebit import packages
    monkeypatch.setattr(run, "load_model", lambda model_id, dtype: (tiny_model(), None))
    monkeypatch.setattr(run, "make_task", lambda *a, **k: fake_task())
    cfg = run.Config(model_id="test/tiny", fmt="mxfp4", task="mmlu", dtype="float32",
                     results_root=str(tmp_path), study="protect", trials_per_bit=3,
                     classes=["scale"], protection="ceiling")
    ex = run.Experiment(cfg).setup()
    ex.golden()
    assert ex.check_determinism() and ex.check_sanity()
    assert ex.fmt.ceiling  # the sanity check switches it off and on again
    ex.run()
    df = pd.read_csv(os.path.join(ex.dir, "trials_scale.csv"))
    assert len(df) == 24 and not (df.outcome == "visible").any()
    dirs = set()
    for person in ("zulal", "mehmet", "mustafa"):
        for r in packages.PACKAGES[person] + packages.PACKAGES[person + "2"]:
            d = packages._dir(r, str(tmp_path))
            assert packages.label(r) and d not in dirs  # no two runs share a folder
            dirs.add(d)
    # the main packages still write under main/
    assert all(os.sep + "main" + os.sep in packages._dir(r, str(tmp_path))
               for r in packages.PACKAGES["zulal"])


class _Tok:
    eos_token_id = 63

    def decode(self, tokens, skip_special_tokens=True):
        return " ".join(str(t) for t in tokens)


def fake_gsm8k(n=4):
    from scalebit.tasks import GSM8K
    t = GSM8K.__new__(GSM8K)
    t.tok, t.max_new, t.eos = _Tok(), 8, {63}
    g = torch.Generator().manual_seed(2)
    t.items = [{"qid": i, "ids": torch.randint(0, 63, (1, 12), generator=g), "answer": "1"}
               for i in range(n)]
    t.info = {"dataset": "fake", "questions": n}
    return t


@pytest.fixture
def gsm(monkeypatch):
    monkeypatch.setattr(run, "load_model", lambda model_id, dtype: (tiny_model(), None))

    def task(*a, **k):
        t = fake_gsm8k()
        # 8 tokens is the limit here: do not let every golden answer count as cut off
        t._stop = lambda tokens: len(tokens) >= t.max_new
        return t
    monkeypatch.setattr(run, "make_task", task)


def _gsm_cfg(root, **kw):
    kw = {"study": "main", "trials_per_bit": 2, "trials_override": {}, **kw}
    return run.Config(model_id="test/tiny", fmt="fp", task="gsm8k", dtype="float32",
                      results_root=str(root), **kw)


def test_gsm8k_margins_and_golden_reuse(tmp_path, gsm, monkeypatch):
    import json
    main = run.Experiment(_gsm_cfg(tmp_path)).setup()
    main.golden()
    path = os.path.join(main.dir, "golden.jsonl")
    rows = [json.loads(x) for x in open(path)]
    assert all(len(r["margins"]) == len(r["tokens"]) and min(r["margins"]) >= 0 for r in rows)
    # as the first round wrote it: no margins; and one answer that no longer matches
    want = [r["tokens"] for r in rows]
    for r in rows:
        r.pop("margins")
    rows[1]["tokens"] = [(t + 1) % 60 for t in rows[1]["tokens"]]
    with open(path, "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
    before = open(path).read()

    ex = run.Experiment(_gsm_cfg(tmp_path, study="margins", trials_per_bit=0)).setup()
    calls = []
    orig = ex.task.golden
    ex.task.golden = lambda m, it: calls.append(it["qid"]) or orig(m, it)
    g = ex.golden()
    assert calls == [1]                                 # only the one that did not match
    assert [g[i]["tokens"] for i in range(4)] == want
    assert all(len(g[i]["margins"]) == len(want[i]) for i in range(4))
    assert open(path).read() == before                  # the main results are not touched
    ex.run()
    assert ex.complete() and not [f for f in os.listdir(ex.dir) if f.startswith("trials_")]


@pytest.mark.parametrize("protection", ["none", "ceiling"])
def test_lm_head_faults(tmp_path, gsm, protection):
    ex = run.Experiment(_gsm_cfg(tmp_path, study="head", target="head", protection=protection,
                                 trials_per_bit=6, classes=["exponent"])).setup()
    assert [l.name for l in ex.fmt.layers] == ["lm_head"]
    assert ex.fmt.layers[0].module is ex.model.lm_head
    ex.golden()
    fp0 = ex.fmt.fingerprint()
    assert ex.check_determinism() and ex.check_sanity()
    ex.run()
    assert ex.complete() and ex.fmt.fingerprint() == fp0
    df = pd.read_csv(os.path.join(ex.dir, "trials_exponent.csv"))
    top = df[df.bit == 7]
    if protection == "none":
        assert ex.dir.endswith("fp_fp32_head") and (top.outcome != "masked").any()
    else:
        assert ex.dir.endswith("fp_fp32_ceiling_head")
        assert not (df.outcome == "visible").any()


def test_second_round_package_end_to_end(tmp_path, gsm, monkeypatch):
    from scalebit import analysis, packages
    kw = {"dtype": "float32", "classes": ["scale"]}
    runs = [packages._run("tiny", "fp", "gsm8k", dtype="float32", trials=(0, {}),
                          study="margins"),
            packages._run("tiny", "nvfp4_safe", "gsm8k", trials=(2, {}), study="protect",
                          site="nan", **kw),
            packages._run("tiny", "mxfp4", "gsm8k", trials=(2, {}), study="protect",
                          protection="ceiling", **kw),
            packages._run("tiny", "mxfp4", "gsm8k", trials=(2, {}), **kw)]
    monkeypatch.setitem(packages.MODELS, "tiny", ("test/tiny", None))
    monkeypatch.setitem(packages.PACKAGES, "tester2", runs)
    root = str(tmp_path / "res")
    rep = packages.run_package("tester2", root)
    assert [s for _, s in rep] == ["done"] * 4
    assert list(packages.status("tester2", root).state) == ["done"] * 4
    z = packages.export("tester2", root)
    packages.collect([z], str(tmp_path / "in"))
    assert sorted(os.listdir(tmp_path / "in"))[-3:] == ["main", "margins", "protect"]
    got = {r["info"]["format_name"] + "/" + analysis.variant_of(r["info"])
           for r in analysis.load(str(tmp_path / "in" / "protect"))}
    assert got == {"nvfp4_safe/nan", "mxfp4/ceiling"}
