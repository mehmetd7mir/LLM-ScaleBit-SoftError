"""The main experiment, split into three independent work packages (one model each).

Each person opens notebooks/run_package.ipynb, sets PERSON and runs all cells. Results go to
<results_root>/main/<model>/... on that person's own Drive; at the end `export()` zips them
into <results_root>/GONDERILECEKLER/ (Turkish: "to send"). The lead unzips every package into one folder and runs the
analysis (notebooks/analyze.ipynb). Packages never write to the same folder.

    zulal    Qwen2.5-3B-Instruct  MMLU + ARC + GSM8K, BF16 compute sub-study, protection and
                                  2-bit fault runs, protection cost benchmark
    mehmet   Qwen2.5-7B-Instruct  MMLU + ARC + GSM8K
    mustafa  Llama-3.1-8B-Instruct MMLU + ARC + GSM8K (gated model: needs HF_TOKEN with Meta access)

MMLU and ARC have 500 questions each; a trial evaluates one question, so the question count
changes only the golden run (and nothing in the trial cost).

    zulal2, mehmet2, mustafa2     second round, same models: our two protections (the "ceiling"
                                  read guard and the NVFP4 safe codes), faults in lm_head, GSM8K
                                  token margins; BF16 compute for the 7B and 8B models

A run that is complete gets a DONE file and is skipped without loading the model, so running
the notebook again after a disconnect only does what is left.
"""

import dataclasses
import gc
import json
import os
import shutil
import time
import traceback

MODELS = {
    "qwen3b": ("Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4"),
    "qwen7b": ("Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4"),
    "llama8b": ("meta-llama/Llama-3.1-8B-Instruct",
                "hugging-quants/Meta-Llama-3.1-8B-Instruct-GPTQ-INT4"),
}
FORMATS = ["fp", "int4_rtn", "int4_gptq", "mxfp4", "nvfp4"]
EXPORT_DIR = "GONDERILECEKLER"  # the folder each person sends to the lead at the end

# trials per bit position: (default, per-class override)
MMLU_TRIALS = (300, {"element": 1000, "tensor_scale": 30})
ARC_TRIALS = (200, {"element": 500, "tensor_scale": 20})
GSM8K_TRIALS = (100, {"element": 300, "tensor_scale": 10})
BF16_TRIALS = (300, {"element": 300, "tensor_scale": 30})
CLAMP_TRIALS = (100, {"tensor_scale": 10})
NAN_TRIALS = (300, {})
CEILING_TRIALS = (200, {})
HEAD_TRIALS = (100, {"sign": 50, "mantissa": 30})
BF16_TRIALS_2 = (200, {"tensor_scale": 20})
DOUBLE_TRIALS = (300, {"tensor_scale": 30})
PERSISTENT_FAULTS = 20


def danger_bit(fmt, dtype="float16"):
    """The bit whose flip breaks answers in the pilot and the 7B comparison (exponent MSB)."""
    if fmt == "fp":
        return ("exponent", 4 if dtype == "float16" else 7)  # word bit 14 in both
    return {"int4_rtn": ("scale", 14), "int4_gptq": ("scale", 14), "mxfp4": ("scale", 7),
            "nvfp4": ("tensor_scale", 30)}[fmt]


def metadata_classes(fmt):
    return {"fp": ["exponent"], "int4_rtn": ["scale", "zero"], "int4_gptq": ["scale", "zero"],
            "mxfp4": ["scale"], "nvfp4": ["scale", "tensor_scale"],
            "nvfp4_safe": ["scale", "tensor_scale"]}[fmt]


def _run(model, fmt, task, dtype="float16", trials=MMLU_TRIALS, persist=False, **kw):
    return {"model": model, "fmt": fmt, "task": task, "dtype": dtype,
            "trials_per_bit": trials[0], "trials_override": dict(trials[1]),
            "persist": danger_bit(fmt, dtype) + (PERSISTENT_FAULTS,) if persist else None, **kw}


def _main_runs(model):
    runs = [_run(model, f, "mmlu", persist=True) for f in FORMATS]
    runs += [_run(model, f, "arc", trials=ARC_TRIALS) for f in FORMATS]
    runs += [_run(model, f, "gsm8k", trials=GSM8K_TRIALS) for f in FORMATS]
    return runs


def _zulal():
    m = "qwen3b"
    runs = _main_runs(m)
    runs += [_run(m, f, "mmlu", dtype="bfloat16", trials=BF16_TRIALS, persist=True)
             for f in FORMATS]
    for f in FORMATS:  # clamp on every metadata bit (FP16: exponent bits)
        runs.append(_run(m, f, "mmlu", trials=CLAMP_TRIALS, protection="clamp",
                         classes=metadata_classes(f)))
    for f in FORMATS:  # 2-bit fault on the critical bit, without and with protection
        cls, bit = danger_bit(f)
        for prot in ("none", "constant+tmr"):
            runs.append(_run(m, f, "mmlu", trials=DOUBLE_TRIALS, fault="double",
                             protection=prot, classes=[cls], bits={cls: [bit]}))
    runs.append({"kind": "overhead", "model": m})
    return runs


def _second(m, bf16_main):
    """Second round: our two protections, the lm_head, and what the main round left open. Quick
    and decisive runs first. Protection runs repeat the seeds of the main MMLU runs, so every
    trial has an unprotected twin there (safe codes: in the plain nvfp4 run next to it)."""
    runs = []

    def add(fmt, task, trials, study, dtype="float16", **kw):
        runs.append(_run(m, fmt, task, dtype=dtype, trials=trials, study=study, **kw))

    def protection(dt):
        for f in ("nvfp4", "nvfp4_safe"):
            add(f, "mmlu", NAN_TRIALS, "protect", dt, site="nan", classes=["scale"])
        for f in FORMATS:
            add(f, "mmlu", CEILING_TRIALS, "protect", dt, protection="ceiling",
                classes=[metadata_classes(f)[0]])

    protection("float16")
    # lm_head: the one large weight matrix no format compresses. GSM8K, because a multiple-choice
    # question only looks at four of its ~150,000 rows.
    add("fp", "gsm8k", HEAD_TRIALS, "head", target="head")
    add("fp", "gsm8k", HEAD_TRIALS, "head", target="head", protection="ceiling",
        classes=["exponent"])
    # safe codes: ordinary trials, and fault-free accuracy on the other tasks
    add("nvfp4_safe", "mmlu", CEILING_TRIALS, "protect", classes=["scale"])
    add("nvfp4_safe", "arc", (100, {}), "protect", site="nan", classes=["scale"])
    add("nvfp4_safe", "gsm8k", (50, {}), "protect", site="nan", classes=["scale"])
    # no trials: the margin of every generated token, to find the near-ties of the main GSM8K runs
    for f in FORMATS:
        add(f, "gsm8k", (0, {}), "margins")
    protection("bfloat16")
    if bf16_main:
        for f in FORMATS:
            add(f, "mmlu", BF16_TRIALS_2, "main", "bfloat16", persist=True)
    else:
        runs.append({"kind": "overhead", "model": m, "study": "protect"})
    return runs


PACKAGES = {
    "zulal": _zulal(),
    "mehmet": _main_runs("qwen7b"),
    "mustafa": _main_runs("llama8b"),
    "zulal2": _second("qwen3b", bf16_main=False),   # its BF16 runs are in the first round
    "mehmet2": _second("qwen7b", bf16_main=True),
    "mustafa2": _second("llama8b", bf16_main=True),
}

# rough seconds per trial on an L4 (MMLU; measured for 7B, scaled by size for the others)
_SEC = {"qwen3b": 0.12, "qwen7b": 0.21, "llama8b": 0.23}
_GSM8K_FACTOR = 3.0      # teacher-forced check plus generation when the text diverges
_GOLDEN_GSM8K_H = 0.25   # per format, 7B
_MC_QUESTIONS = 500      # golden run of mmlu and arc: one forward pass per question


def _config(r, results_root):
    from .run import Config
    model_id, gptq_id = MODELS[r["model"]]
    keys = {f.name for f in dataclasses.fields(Config)}
    kw = {"study": "main", **{k: v for k, v in r.items() if k in keys}}
    return Config(model_id=model_id, gptq_id=gptq_id if r["fmt"] == "int4_gptq" else None,
                  results_root=results_root, **kw)


def _classes(fmt, dtype):
    import torch
    from .formats import make_format
    return make_format(fmt, getattr(torch, dtype), "x" if fmt == "int4_gptq" else None).classes


def planned_trials(r):
    widths = _classes(r["fmt"], r["dtype"])
    classes = r.get("classes") or list(widths)
    bits = r.get("bits") or {}
    if r.get("site", "any") == "nan":  # the block decides the bit: n trials in all
        return sum(r["trials_override"].get(c, r["trials_per_bit"]) for c in classes)
    n = 0
    for c in classes:
        k = len(bits[c]) if c in bits else widths[c]
        n += k * r["trials_override"].get(c, r["trials_per_bit"])
    return n


def label(r):
    if r.get("kind") == "overhead":
        return f"{r['model']} protection cost benchmark"
    s = f"{r['model']} {r['task']} {r['fmt']} {r['dtype']}"
    if r.get("protection", "none") != "none":
        s += f" protection={r['protection']}"
    if r.get("fault", "single") != "single":
        s += f" fault={r['fault']}"
    if r.get("target", "layers") == "head":
        s += " faults in lm_head"
    if r.get("study") == "margins":
        s += " token margins (no trials)"
    if r.get("site", "any") == "nan":
        s += " on blocks one flip from NaN"
    if r.get("persist"):
        s += f" +persistent {r['persist'][0]} b{r['persist'][1]}"
    return s


def estimate_hours(person):
    total = 0.0
    for r in PACKAGES[person]:
        if r.get("kind") == "overhead":
            total += 0.05
            continue
        base = _SEC.get(r["model"], 0.2)
        sec = base * (_GSM8K_FACTOR if r["task"] == "gsm8k" else 1.0)
        h = planned_trials(r) * sec / 3600 + 0.05  # + load and convert
        if r["task"] == "gsm8k" and r.get("study", "main") != "main" and r["fmt"] in FORMATS:
            h += 0.02  # golden answers of the main round are reused
        elif r["task"] == "gsm8k":
            h += _GOLDEN_GSM8K_H * base / _SEC["qwen7b"]
        else:
            h += _MC_QUESTIONS * base / 3600
        if r.get("persist"):
            h += r["persist"][2] * 100 * base / 3600
        total += h
    return total


def _dir(r, results_root):
    if r.get("kind") == "overhead":
        d = os.path.join(results_root, r.get("study", "main"), "_overhead")
        os.makedirs(d, exist_ok=True)
        return d
    return _config(r, results_root).out_dir()


def stale(r, results_root):
    """A result folder written by code before v3.0.0: its mmlu was tinyMMLU (100 questions),
    and its run_info has no task_info. Such a folder must not be resumed or counted as done."""
    if r.get("kind") == "overhead" or r["task"] not in ("mmlu", "arc"):
        return False
    path = os.path.join(_config(r, results_root).out_dir(), "run_info.json")
    if not os.path.exists(path):
        return False
    try:
        with open(path) as f:
            info = json.load(f)[-1]
    except (ValueError, IndexError):
        return False
    return not info.get("task_info")


STALE_MSG = ("Results from an older code version are in {root} ({n} runs). They use other "
             "questions and must not be mixed in. Rename that folder on Google Drive (for example "
             "to LLM-ScaleBit-Results_old), then Run all again.")


def _done_rows(path):
    import csv
    if not os.path.exists(path):
        return 0
    with open(path, newline="") as f:
        return sum(1 for row in csv.DictReader(f) if row.get("status") == "ok")


def status(person, results_root):
    """One line per run: done/planned trials, without loading any model."""
    import pandas as pd
    rows = []
    for i, r in enumerate(PACKAGES[person], 1):
        d = _dir(r, results_root)
        if r.get("kind") == "overhead":
            ok = os.path.exists(os.path.join(d, f"overhead_{r['model']}.csv"))
            rows.append({"#": i, "run": label(r), "trials": "-", "persistent": "-",
                         "state": "done" if ok else "todo"})
            continue
        done = sum(_done_rows(os.path.join(d, f)) for f in os.listdir(d)
                   if f.startswith("trials_"))
        want = planned_trials(r)
        pers = "-"
        if r.get("persist"):
            cls, bit, n = r["persist"]
            pers = f"{_done_rows(os.path.join(d, f'persistent_{cls}_b{bit}.csv'))}/{n}"
        state = "OLD DATA" if stale(r, results_root) else \
            "done" if os.path.exists(os.path.join(d, "DONE")) else \
            ("failed" if os.path.exists(os.path.join(d, "FAILED")) else
             ("started" if done else "todo"))
        rows.append({"#": i, "run": label(r), "trials": f"{done}/{want}", "persistent": pers,
                     "state": state})
    df = pd.DataFrame(rows)
    left = sum(1 for x in rows if x["state"] != "done")
    old = sum(1 for x in rows if x["state"] == "OLD DATA")
    if old:
        print("STOP: " + STALE_MSG.format(root=results_root, n=old))
    print(f"{person}: {len(rows) - left}/{len(rows)} runs done; "
          f"full package about {estimate_hours(person):.1f} L4 hours [estimate]")
    return df


def run_package(person, results_root, only=None):
    """Run every run of the package in order. A failing run is logged and skipped."""
    import torch
    from .run import Experiment
    report = []
    old = [r for r in PACKAGES[person] if stale(r, results_root)]
    if old:
        raise RuntimeError(STALE_MSG.format(root=results_root, n=len(old)))
    for i, r in enumerate(PACKAGES[person], 1):
        if only and i not in only:
            continue
        d = _dir(r, results_root)
        tag = f"[{i}/{len(PACKAGES[person])}] {label(r)}"
        if os.path.exists(os.path.join(d, "DONE")):
            print(f"{tag}: already done")
            continue
        print(f"\n========== {tag} ==========")
        t0, ex = time.time(), None
        try:
            if r.get("kind") == "overhead":
                import pandas as pd
                from .overhead import benchmark
                pd.DataFrame(benchmark()).to_csv(
                    os.path.join(d, f"overhead_{r['model']}.csv"), index=False)
                report.append((tag, "done"))
                continue
            ex = Experiment(_config(r, results_root)).setup()
            gold = ex.golden()
            if any(not g["finite"] for g in gold.values()):
                raise RuntimeError("NaN/Inf in the fault-free run: this model does not work in "
                                   "this compute dtype. Run skipped; send the output to Mehmet.")
            if not (ex.check_determinism() and ex.check_sanity()):
                raise RuntimeError("a check failed; this run is skipped. Send the output above.")
            ex.run()
            if r.get("persist"):
                ex.run_persistent(*r["persist"])
            if not ex.complete():
                raise RuntimeError("trials missing after the run")
            with open(os.path.join(d, "DONE"), "w") as f:
                f.write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
            if os.path.exists(os.path.join(d, "FAILED")):
                os.remove(os.path.join(d, "FAILED"))
            report.append((tag, "done"))
        except Exception:
            err = traceback.format_exc()
            print(err)
            with open(os.path.join(d, "FAILED"), "w") as f:
                f.write(err)
            report.append((tag, "FAILED"))
        finally:
            del ex
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        print(f"{tag}: {(time.time() - t0) / 60:.1f} min")
    print("\nsummary of this session:")
    for tag, s in report:
        print(f"  {s:6s} {tag}")
    return report


def export(person, results_root):
    """Zip this package's results into <results_root>/GONDERILECEKLER/ for sending."""
    models = sorted({r["model"] for r in PACKAGES[person]})
    out = os.path.join(results_root, EXPORT_DIR)
    os.makedirs(out, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M")
    staging = os.path.join("/tmp", f"scalebit_export_{person}")
    shutil.rmtree(staging, ignore_errors=True)
    for study in sorted({r.get("study", "main") for r in PACKAGES[person]}):
        for name in [MODELS[m][0].split("/")[-1] for m in models] + ["_overhead"]:
            src = os.path.join(results_root, study, name)
            if os.path.isdir(src):
                shutil.copytree(src, os.path.join(staging, study, name))
    st = status(person, results_root)
    os.makedirs(staging, exist_ok=True)
    st.to_csv(os.path.join(staging, f"STATUS_{person}.csv"), index=False)
    with open(os.path.join(staging, f"STATUS_{person}.json"), "w") as f:
        json.dump({"person": person, "time": stamp}, f)
    path = shutil.make_archive(os.path.join(out, f"{person}_{stamp}"), "zip", staging)
    shutil.rmtree(staging, ignore_errors=True)
    print(f"written: {path} ({os.path.getsize(path) / 2**20:.1f} MB)")
    return path


def collect(zips, dest):
    """Lead: unzip the packages' zips into one results root (dest/main/<model>/...)."""
    import zipfile
    os.makedirs(dest, exist_ok=True)
    for z in zips:
        with zipfile.ZipFile(z) as f:
            f.extractall(dest)
        print(f"unpacked {os.path.basename(z)}")
    return os.path.join(dest, "main")
