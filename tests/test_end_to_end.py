"""Whole pipeline on a tiny random Qwen2 model on the CPU: setup, golden, checks, trials,
variants (clamp, double faults with constant-bit protection), persistent faults, resume, and the
analysis report. The task is MMLU-shaped with random prompts, so no download is needed."""

import json
import os

import pandas as pd
import pytest
import torch

transformers = pytest.importorskip("transformers")

from scalebit import analysis, run  # noqa: E402
from scalebit.tasks import MMLU  # noqa: E402


def tiny_model():
    cfg = transformers.Qwen2Config(hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, vocab_size=64,
                                   max_position_embeddings=128)
    torch.manual_seed(0)
    m = transformers.Qwen2ForCausalLM(cfg).to(torch.float32).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def fake_task(n=12):
    t = MMLU.__new__(MMLU)
    t.letters = torch.tensor([10, 11, 12, 13])
    g = torch.Generator().manual_seed(1)
    t.items = [{"qid": i, "ids": torch.randint(0, 64, (1, 20), generator=g), "answer": i % 4,
                "src": 100 + i} for i in range(n)]
    t.info = {"dataset": "fake", "questions": n}
    return t


@pytest.fixture
def patched(monkeypatch):
    model = tiny_model()
    monkeypatch.setattr(run, "load_model", lambda model_id, dtype: (model, None))
    monkeypatch.setattr(run, "make_task", lambda *a, **k: fake_task())
    return model


def make(tmp_path, fmt, **kw):
    cfg = run.Config(model_id="test/tiny", fmt=fmt, task="mmlu", dtype="float32",
                     results_root=str(tmp_path), study="main", trials_per_bit=3,
                     trials_override={"element": 3, "tensor_scale": 2}, **kw)
    ex = run.Experiment(cfg).setup()
    ex.golden()
    assert ex.check_determinism()
    assert ex.check_sanity()
    return ex


@pytest.mark.parametrize("fmt", ["fp", "int4_rtn", "mxfp4", "nvfp4"])
def test_pipeline(tmp_path, patched, fmt):
    ex = make(tmp_path, fmt)
    fp0 = ex.fmt.fingerprint()
    ex.run()
    assert ex.complete() and ex.fmt.fingerprint() == fp0
    df = pd.concat([pd.read_csv(os.path.join(ex.dir, f)) for f in os.listdir(ex.dir)
                    if f.startswith("trials_")])
    assert len(df) == sum(3 * w if c != "tensor_scale" else 2 * w
                          for c, w in ex.fmt.classes.items())
    assert set(df.outcome) <= {"masked", "sdc", "visible"}
    # resume: a second run does nothing new
    ex.run()
    df2 = pd.concat([pd.read_csv(os.path.join(ex.dir, f)) for f in os.listdir(ex.dir)
                     if f.startswith("trials_")])
    assert len(df2) == len(df)
    cls, bit = ex.fmt.sanity
    ex.run_persistent(cls, bit, n_faults=2)
    assert ex.fmt.fingerprint() == fp0
    t = analysis.report(str(tmp_path / "main"), plots=False)
    assert len(t["fit"]) == 1 and len(t["persistent"]) == 1


def test_variants(tmp_path, patched):
    base = make(tmp_path, "mxfp4")
    base.run()
    clamp = make(tmp_path, "mxfp4", protection="clamp", classes=["scale"], bits={"scale": [7]})
    clamp.run()
    dbl = make(tmp_path, "mxfp4", fault="double", classes=["scale"], bits={"scale": [7]})
    dbl.run()
    prot = make(tmp_path, "mxfp4", fault="double", protection="constant", classes=["scale"],
                bits={"scale": [7]})
    prot.run()
    for ex in (clamp, dbl, prot):
        assert ex.complete()
    rows = pd.read_csv(os.path.join(dbl.dir, "trials_scale.csv"))
    assert (rows.bit == 7).all() and (rows.bit2 == 6).all()
    # paired seeds: same layer/field/question as the base trials of bit 7
    b = pd.read_csv(os.path.join(base.dir, "trials_scale.csv"))
    b7 = b[b.bit == 7].sort_values("t")[["layer", "field", "qid"]].values.tolist()
    assert rows.sort_values("t")[["layer", "field", "qid"]].values.tolist() == b7
    # clamp: never NaN
    c = pd.read_csv(os.path.join(clamp.dir, "trials_scale.csv"))
    assert not (c.outcome == "visible").any()
    # constant protection: bits 7 and 6 of small E8M0 scales are constant -> fully corrected
    p = pd.read_csv(os.path.join(prot.dir, "trials_scale.csv"))
    with open(os.path.join(prot.dir, "constant_bits.json")) as f:
        const = json.load(f)["scale"]
    for r in p.itertuples():
        fixed = sum(str(x) in const[r.layer] for x in (7, 6))
        assert r.corrected == fixed
        if fixed == 2:
            assert r.outcome == "masked"
    t = analysis.report(str(tmp_path / "main"), plots=False)
    assert set(t["avf_by_position"].variant) == {"base", "clamp", "2bit", "constant_2bit"}
    assert "fit_clamp" in t and len(t["fit_clamp"]) == 1
    assert len(t["protection_comparison"]) == 1
    from scalebit import paper
    files = paper.write(t, str(tmp_path / "main"), str(tmp_path / "paper"))
    names = {os.path.basename(f) for f in files}
    assert {"tab_fit.tex", "tab_protection.tex", "tab_double.tex", "fig_avf.pdf",
            "numbers.tex"} <= names
    assert "Clamp" in open(tmp_path / "paper" / "tables" / "tab_protection.tex").read()


def test_package_runner_done_marker_export_collect(tmp_path, patched, monkeypatch):
    from scalebit import packages
    runs = [packages._run("tiny", "mxfp4", "mmlu", dtype="float32", trials=(2, {"element": 2}),
                          persist=False),
            packages._run("tiny", "nvfp4", "mmlu", dtype="float32", trials=(2, {"element": 2,
                          "tensor_scale": 1}), fault="double", protection="constant+tmr",
                          classes=["tensor_scale"], bits={"tensor_scale": [30]})]
    runs[0]["persist"] = ("scale", 7, 2)
    monkeypatch.setitem(packages.MODELS, "tiny", ("test/tiny", None))
    monkeypatch.setitem(packages.PACKAGES, "tester", runs)
    root = str(tmp_path / "res")
    rep = packages.run_package("tester", root)
    assert [s for _, s in rep] == ["done", "done"]
    st = packages.status("tester", root)
    assert list(st.state) == ["done", "done"]
    assert packages.run_package("tester", root) == []      # everything skipped
    z = packages.export("tester", root)
    assert os.path.dirname(z) == os.path.join(root, "GONDERILECEKLER")
    main = packages.collect([z], str(tmp_path / "merged"))
    t = analysis.report(main, plots=False)
    assert len(t["fit"]) == 1 and len(t["persistent"]) == 1
    # lead, on a laptop: zips -> merged results -> paper/results/
    from scalebit import paper
    paper_dir = tmp_path / "paper"
    paper_dir.mkdir()
    (paper_dir / "main.tex").write_text("keep me")
    t2 = paper.build([z], str(paper_dir))
    assert (paper_dir / "main.tex").read_text() == "keep me"
    nums = (paper_dir / "results" / "numbers.tex").read_text()
    assert r"\csname R:fit/tiny/mmlu/fp32/mxfp4\endcsname" in nums
    assert (paper_dir / "results" / "tables" / "tab_persistent.tex").exists()
    assert len(t2["fit"]) == 1
    paper.build([z], str(paper_dir))                       # second run replaces results/
    # a folder written by code before v3.0.0 (no task_info) is refused, not resumed
    info_path = os.path.join(packages._config(runs[0], root).out_dir(), "run_info.json")
    hist = json.load(open(info_path))
    hist[-1].pop("task_info")
    json.dump(hist, open(info_path, "w"))
    assert packages.status("tester", root).state.iloc[0] == "OLD DATA"
    with pytest.raises(RuntimeError, match="older code version"):
        packages.run_package("tester", root)
    with pytest.raises(FileExistsError):                   # never wipes a folder it did not make
        paper.write(t2, main, str(paper_dir))


def test_all_package_configs_build(tmp_path):
    from scalebit import packages
    for person, runs in packages.PACKAGES.items():
        for r in runs:
            if r.get("kind") == "overhead":
                continue
            cfg = packages._config(r, str(tmp_path))
            assert packages.planned_trials(r) > 0 or r["study"] == "margins"
            assert cfg.out_dir().startswith(str(tmp_path / r.get("study", "main")))
        assert 2 < packages.estimate_hours(person) < 12


def test_golden_from_another_question_set_is_refused(tmp_path, patched):
    ex = make(tmp_path, "mxfp4")
    path = os.path.join(ex.dir, "golden.jsonl")
    rows = [json.loads(x) for x in open(path)]
    rows[0]["src"] = 999                     # as if written for other questions
    with open(path, "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(RuntimeError, match="another question set"):
        ex.golden()
