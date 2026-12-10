"""Paper-ready output: LaTeX tables, PDF figures and a numbers file from analysis.report().

From the command line (CPU is enough, no GPU or model download):

    python -m scalebit.paper --paper <paper folder> zulal_*.zip mehmet_*.zip mustafa_*.zip

unzips the packages into <first zip's folder>/_merged, runs the analysis there (CSV tables and
PNG plots in _merged/main/analysis/) and writes the paper files to <paper folder>/results/.
From Python:

    paper.write(tables, results_root, out_dir)

writes
    out_dir/numbers.tex   every number the text uses, as \\R{key}; the file lists all keys
    out_dir/tables/*.tex  bare tabular environments (captions stay in the paper's sections)
    out_dir/figures/*.pdf one figure per file, sized for IEEE two-column pages

The paper folder (04_Makale/) holds the same three names; unzipping out_dir over it replaces the
old results. The sections \\input a table only if its file exists and show a red placeholder
otherwise, so the draft compiles at every stage.

All numbers are relative FIT per weight (analysis.fit_table) or AVF shares; the conventions are
the ones in analysis.py. A table or figure whose data is missing is not written.
"""

import glob
import math
import os
import shutil

import numpy as np
import pandas as pd

from .analysis import variant_of

FORMAT_ORDER = ["fp16", "bf16", "int4_rtn", "int4_gptq", "mxfp4", "nvfp4"]
FORMAT_TEX = {"fp16": "FP16", "bf16": "BF16", "fp32": "FP32", "int4_rtn": "INT4-RTN",
              "int4_gptq": "INT4-GPTQ", "mxfp4": "MXFP4", "nvfp4": "NVFP4", "int4": "INT4"}
FP = ("fp16", "bf16", "fp32")
DTYPE_TEX = {"float16": "FP16", "bfloat16": "BF16", "float32": "FP32"}
CLASS_TEX = {"element": "E", "scale": "S", "zero": "Z", "tensor_scale": "T", "exponent": "X",
             "mantissa": "M", "sign": "Sg"}
TASK_ORDER = ["mmlu", "arc", "gsm8k", "tinymmlu"]
TASK_TEX = {"mmlu": "MMLU", "arc": "ARC", "gsm8k": "GSM8K", "tinymmlu": "tinyMMLU"}
CLASS_ORDER = ["sign", "exponent", "mantissa", "element", "scale", "zero", "tensor_scale"]
MARKER = ".scalebit_generated"
CRITICAL = {"fp16": ("exponent", 4), "bf16": ("exponent", 7), "int4_rtn": ("scale", 14),
            "int4_gptq": ("scale", 14), "mxfp4": ("scale", 7), "nvfp4": ("tensor_scale", 30)}


# ---------------------------------------------------------------- formatting

def model_key(name):
    n = name.lower()
    for k, tag in (("qwen", "qwen"), ("llama", "llama")):
        if k in n:
            for size in ("0.5b", "1.5b", "3b", "7b", "8b", "14b", "70b"):
                if f"-{size}" in n:
                    return tag + size.replace(".", "p")
    return "".join(c for c in n if c.isalnum())


def model_tex(name):
    return name.replace("Meta-", "").replace("-Instruct", "")


def num(x, digits=2):
    """Number for LaTeX: 0, plain with `digits` significant digits, or a x 10^e."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    if math.isinf(x):
        return r"\ensuremath{\infty}"
    if x == 0:
        return "0"
    e = math.floor(math.log10(abs(x)))
    if -2 <= e < 4:
        s = f"{x:.{max(digits - 1 - e, 0)}f}"
        return s
    m = x / 10 ** e
    m = f"{m:.{digits - 1}f}"
    if m.startswith("10"):  # 9.96 -> 10.0
        m, e = f"{1:.{digits - 1}f}", e + 1
    return rf"\ensuremath{{{m}\times10^{{{e}}}}}"


def pct(x, digits=0):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    return f"{100 * x:.{digits}f}"


def ratio(x):
    """Reduction factor FP/format, e.g. 70x."""
    if x is None or (isinstance(x, float) and (math.isnan(x))):
        return "--"
    if math.isinf(x):
        return r"\ensuremath{\infty}"
    return (f"{x:.0f}" if x >= 10 else f"{x:.1f}") + r"\ensuremath{\times}"


def _red(fit_vs_fp):
    """FP/format reduction factor from fit_vs_fp: nan stays nan (no baseline), 0 gives inf."""
    x = float(fit_vs_fp)
    return math.nan if math.isnan(x) else (math.inf if x <= 0 else 1 / x)


def ci(lo, hi):
    return f"[{num(lo)}, {num(hi)}]"


def _fmt_sorted(fmts):
    return sorted(fmts, key=lambda f: FORMAT_ORDER.index(f) if f in FORMAT_ORDER else 99)


def _models(df):
    order = {"qwen3b": 0, "qwen7b": 1, "llama8b": 2}
    return sorted(df.model.unique(), key=lambda m: (order.get(model_key(m), 9), m))


def _tabular(colspec, header, rows, header2=None):
    out = [rf"\begin{{tabular}}{{@{{}}{colspec}@{{}}}}", r"\toprule"]
    if header2:
        out += [header2 + r" \\"]
    out += [" & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        out.append(r if isinstance(r, str) else " & ".join(r) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(out)


def _sel(df, **kw):
    if df is None or df.empty:
        return pd.DataFrame()
    m = pd.Series(True, index=df.index)
    for k, v in kw.items():
        m &= df[k] == v
    return df[m]


def _main_dtype(df):
    """The compute dtype of the main measurement: FP16 when present (always, in the study)."""
    if df is None or df.empty:
        return "float16"
    return "float16" if "float16" in set(df.dtype) else df.dtype.mode().iloc[0]


def _fp_name(dtype):
    return {"float16": "fp16", "bfloat16": "bf16", "float32": "fp32"}[dtype]


# ---------------------------------------------------------------- numbers

class Numbers:
    def __init__(self):
        self.d = {}

    def set(self, key, value, raw=None):
        self.d[key] = (value, raw)

    def tex(self):
        lines = ["% Generated by scalebit.paper -- do not edit; rerun notebooks/analyze.ipynb.",
                 "% Use in the text as \\R{key}. Keys and values:"]
        for k in sorted(self.d):
            v, raw = self.d[k]
            lines.append(f"%   {k} = {v}" + (f"   ({raw:.6g})" if isinstance(raw, float) else ""))
        for k in sorted(self.d):
            lines.append(rf"\expandafter\def\csname R:{k}\endcsname{{{self.d[k][0]}}}")
        return "\n".join(lines) + "\n"


def _range(vals, f):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and
                                                       (math.isnan(v) or math.isinf(v)))]
    if not vals:
        return None
    lo, hi = min(vals), max(vals)
    return f(lo) if f(lo) == f(hi) else f"{f(lo)}--{f(hi)}"


def _numbers(t, overhead, runs=()):
    N = Numbers()
    for r in runs:  # how many layers hold the critical bit constant
        i, const = r["info"], r.get("constant_bits")
        fmt = i["format_name"]
        if not const or fmt not in CRITICAL or variant_of(i) != "base":
            continue
        c, b = CRITICAL[fmt]
        layers = const.get(c) or []
        k = sum(str(b) in L for L in layers)
        key = f"const/{model_key(i['model_id'].split('/')[-1])}/{DTYPE_TEX[i['dtype']].lower()}/{fmt}"
        if i["task"] == "mmlu" and layers:
            N.set(key, f"{k} of {len(layers)}", k / len(layers))
    fit = t.get("fit", pd.DataFrame())
    for r in fit.itertuples():
        k = f"{model_key(r.model)}/{r.task}/{DTYPE_TEX[r.dtype].lower()}/{r.format}"
        N.set(f"fit/{k}", num(r.fit), r.fit)
        N.set(f"fitci/{k}", ci(r.fit_lo, r.fit_hi))
        if r.format not in FP:
            red, red_min = _red(r.fit_vs_fp), _red(r.fit_vs_fp_worst)
            if not math.isnan(red):
                N.set(f"red/{k}", ratio(red), red)
                N.set(f"redmin/{k}", ratio(red_min), red_min)
            N.set(f"metafit/{k}", pct(r.metadata_fit_share), r.metadata_fit_share)
            N.set(f"metabits/{r.format}", pct(r.metadata_bit_share, 1), r.metadata_bit_share)
    md = _main_dtype(fit)
    main = _sel(fit, task="mmlu", dtype=md)
    four = main[~main.format.isin(FP)]
    if not four.empty:
        reds = [_red(x) for x in four.fit_vs_fp]
        N.set("red/range", _range(reds, lambda x: f"{x:.0f}" if x >= 10 else f"{x:.1f}"))
        N.set("metabits/range", _range(list(four.metadata_bit_share), lambda x: pct(x, 1)))
        N.set("metafit/range", _range(list(four.metadata_fit_share), pct))
    for task in ("arc", "gsm8k"):  # the same headline ratio on the other tasks
        other = _sel(fit, task=task, dtype=md)
        other = other[~other.format.isin(FP)] if not other.empty else other
        if not other.empty:
            N.set(f"red/range/{task}", _range([_red(x) for x in other.fit_vs_fp],
                                              lambda x: f"{x:.0f}" if x >= 10 else f"{x:.1f}"))
    nt = _sel(t.get("fit_no_near_tie"), task="mmlu", dtype=md)
    for r in nt.itertuples():
        k = f"{model_key(r.model)}/{r.task}/{DTYPE_TEX[r.dtype].lower()}/{r.format}"
        N.set(f"fitnt/{k}", num(r.fit), r.fit)
        if r.format not in FP and not math.isnan(_red(r.fit_vs_fp)):
            N.set(f"rednt/{k}", ratio(_red(r.fit_vs_fp)), _red(r.fit_vs_fp))

    allcls = _sel(t.get("avf_by_class"), variant="base")
    for (m, task, fmt, dtype), g in (allcls.groupby(["model", "task", "format", "dtype"])
                                     if not allcls.empty else []):
        if g.fail.sum():
            v = g.visible.sum() / g.fail.sum()
            N.set(f"visible/{model_key(m)}/{task}/{DTYPE_TEX[dtype].lower()}/{fmt}", pct(v), v)
    cls = _sel(t.get("avf_by_class"), variant="base", task="mmlu", dtype=md)
    el = cls[(cls["class"] == "element") & ~cls.format.isin(FP)] if not cls.empty else cls
    if not el.empty:
        from .analysis import clopper_pearson
        n, k = int(el.n.sum()), int(el.fail.sum())
        N.set("elem/trials", f"{n:,}".replace(",", "{,}"), float(n))
        N.set("elem/fail", str(k), float(k))
        hi = clopper_pearson(k, n)[1]
        N.set("elem/avfhi", num(hi), hi)
    pos = _sel(t.get("avf_by_position"), variant="base")
    if not pos.empty:
        meta_fail = pos[pos.metadata & ~pos.format.isin(FP)].fail.sum()
        all_fail = pos[~pos.format.isin(FP)].fail.sum()
        if all_fail:
            N.set("failmeta/share", pct(meta_fail / all_fail), meta_fail / all_fail)
            N.set("failmeta/count", f"{int(meta_fail)} of {int(all_fail)}")
        for fmt, (c, b) in CRITICAL.items():
            g = pos[(pos.format == fmt) & (pos["class"] == c) & (pos.bit == b) &
                    (pos.task == "mmlu")]
            for r in g.itertuples():
                k = f"{model_key(r.model)}/{r.task}/{DTYPE_TEX[r.dtype].lower()}/{fmt}"
                N.set(f"critavf/{k}", pct(r.avf), r.avf)
        N.set("trials/total", f"{int(pos.n.sum()):,}".replace(",", "{,}"), float(pos.n.sum()))

    if not fit.empty:
        N.set("count/models", str(fit.model.nunique()), float(fit.model.nunique()))
        N.set("count/tasks", str(fit.task.nunique()), float(fit.task.nunique()))
    ntq = _sel(t.get("near_tie_questions"), task="mmlu", dtype=md)
    if not ntq.empty:
        N.set("neartie/range", _range(list(ntq.near_tie_questions.astype(float)),
                                      lambda x: f"{x:.0f}"))
    per = t.get("persistent", pd.DataFrame())
    if not per.empty:
        N.set("persist/faults", str(int(per.faults.sum())), float(per.faults.sum()))
        for r in per.itertuples():
            k = f"{model_key(r.model)}/{DTYPE_TEX[r.dtype].lower()}/{r.format}"
            N.set(f"persist/{k}", pct(r.mean_share_broken), r.mean_share_broken)
            N.set(f"persistacc/{k}", pct(r.mean_accuracy_faulty), r.mean_accuracy_faulty)
        p16 = per[per.dtype == md]
        N.set("persist/range", _range(list(p16.mean_share_broken), pct))

    base = _sel(t.get("fit"), task="mmlu")
    prot = _sel(t.get("fit_constant_bits_tmr_protected"), task="mmlu")
    const = _sel(t.get("fit_constant_bits_protected"), task="mmlu")
    removed = []
    for r in base.itertuples():
        k = (r.model, r.task, r.format, r.dtype)
        key = f"{model_key(r.model)}/{r.task}/{DTYPE_TEX[r.dtype].lower()}/{r.format}"
        for name, tab in (("removed", prot), ("removedconst", const)):
            p = tab[(tab.model == k[0]) & (tab.format == k[2]) & (tab.dtype == k[3])]
            if not p.empty and r.fit > 0:
                share = 1 - float(p.fit.iloc[0]) / r.fit
                N.set(f"{name}/{key}", pct(share), share)
                if name == "removed" and r.format not in FP and r.dtype == md:
                    removed.append(share)
    if removed:
        N.set("removed/range", _range(removed, pct))

    if overhead is not None and not overhead.empty:
        for r in overhead.itertuples():
            N.set(f"overhead/{r.format}/{r.mode}", f"{r.overhead_pct:.0f}", float(r.overhead_pct))
            N.set(f"ms/{r.format}/{r.mode}", f"{r.ms:.2f}", float(r.ms))
    return N


# ---------------------------------------------------------------- tables

def table_fit(fit, task="mmlu", dtype=None):
    f = _sel(fit, task=task, dtype=dtype or _main_dtype(fit))
    if f.empty:
        return None
    models = _models(f)
    header = ["Format", "Bits/w"] + [h for m in models for h in ("FIT [95\\% CI]", "FP/fmt")]
    header2 = " & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{model_tex(m)}}}" for m in models)
    rows = []
    for fmt in _fmt_sorted(f.format.unique()):
        g = f[f.format == fmt]
        cells = [FORMAT_TEX.get(fmt, fmt), num(float(g.bits_per_weight.iloc[0]), 4)]
        for m in models:
            r = g[g.model == m]
            if r.empty:
                cells += ["--", "--"]
                continue
            r = r.iloc[0]
            red = "1" if fmt in FP else ratio(_red(r.fit_vs_fp))
            cells += [f"{num(r.fit)} {ci(r.fit_lo, r.fit_hi)}", red]
        rows.append(cells)
    return _tabular("lr" + "rr" * len(models), header, rows, header2)


def table_metadata(fit, task="mmlu", dtype=None):
    f = _sel(fit, task=task, dtype=dtype or _main_dtype(fit))
    f = f[~f.format.isin(FP)] if not f.empty else f
    if f.empty:
        return None
    models = _models(f)
    header = ["Format", "Metadata bits (\\%)"] + [f"{model_tex(m)} (\\%)" for m in models]
    rows = []
    for fmt in _fmt_sorted(f.format.unique()):
        g = f[f.format == fmt]
        cells = [FORMAT_TEX.get(fmt, fmt), pct(float(g.metadata_bit_share.iloc[0]), 1)]
        for m in models:
            r = g[g.model == m]
            cells.append("--" if r.empty else
                         f"{pct(r.metadata_fit_share.iloc[0])} ($\\geq${pct(r.metadata_fit_share_min.iloc[0])})")
        rows.append(cells)
    return _tabular("lr" + "r" * len(models), header, rows)


def table_persistent(per):
    if per is None or per.empty:
        return None
    models = _models(per)
    header = ["Format", "Compute", "Fault bit"] + [model_tex(m) for m in models]
    rows = []
    keys = per[["format", "dtype", "class", "bit"]].drop_duplicates()
    keys = keys.assign(o=[(FORMAT_ORDER.index(f) if f in FORMAT_ORDER else 9, d)
                          for f, d in zip(keys.format, keys.dtype)]).sort_values("o")
    for k in keys.itertuples():
        g = per[(per.format == k.format) & (per.dtype == k.dtype)]
        cells = [FORMAT_TEX.get(k.format, k.format), DTYPE_TEX[k.dtype],
                 f"{CLASS_TEX.get(k[3], k[3])}{k.bit}"]
        for m in models:
            r = g[g.model == m]
            if r.empty:
                cells.append("--")
                continue
            r = r.iloc[0]
            cells.append(f"{pct(r.mean_share_broken)}\\% ({pct(r.mean_accuracy_faulty)}/"
                         f"{pct(r.accuracy_golden)})")
        rows.append(cells)
    return _tabular("lll" + "r" * len(models), header, rows)


def _visible(cls, model, fmt, dtype):
    g = cls[(cls.model == model) & (cls.format == fmt) & (cls.dtype == dtype)]
    fail = g.fail.sum()
    return (g.visible.sum() / fail) if fail else math.nan, int(fail), int(g.n.sum())


def table_dtype(t):
    """FP16 vs BF16 compute, for every model that has both."""
    cls = _sel(t.get("avf_by_class"), variant="base", task="mmlu")
    fit = _sel(t.get("fit"), task="mmlu")
    if cls.empty or "bfloat16" not in set(cls.dtype):
        return None
    out = []
    for m in _models(cls[cls.dtype == "bfloat16"]):
        out.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{model_tex(m)}}}}} \\")
        have = set(cls[(cls.model == m) & (cls.dtype == "bfloat16")].format)
        fmts = (["fp"] if have & set(FP) else []) + _fmt_sorted(have - set(FP))
        for fmt in fmts:
            cells = ["FP" if fmt == "fp" else FORMAT_TEX.get(fmt, fmt)]
            for dtype in ("float16", "bfloat16"):
                name = _fp_name(dtype) if fmt == "fp" else fmt
                f = fit[(fit.model == m) & (fit.format == name) & (fit.dtype == dtype)]
                vis, _, _ = _visible(cls, m, name, dtype)
                cells += ["--" if f.empty else num(float(f.fit.iloc[0])),
                          "--" if math.isnan(vis) else pct(vis)]
            out.append(cells)
    header = ["Format", "FIT", "Visible (\\%)", "FIT", "Visible (\\%)"]
    header2 = r" & \multicolumn{2}{c}{FP16 compute} & \multicolumn{2}{c}{BF16 compute}"
    return _tabular("lrrrr", header, out, header2)


def table_tasks(fit, dtype=None):
    f = _sel(fit, dtype=dtype or _main_dtype(fit))
    if f.empty or f.task.nunique() < 2:
        return None
    models = _models(f)
    tasks = [x for x in TASK_ORDER if x in set(f.task)]
    header = ["Format"] + [TASK_TEX.get(x, x) for m in models for x in tasks]
    header2 = " & " + " & ".join(rf"\multicolumn{{{len(tasks)}}}{{c}}{{{model_tex(m)}}}"
                                  for m in models)
    rows = []
    for fmt in _fmt_sorted(f.format.unique()):
        cells = [FORMAT_TEX.get(fmt, fmt)]
        for m in models:
            for task in tasks:
                r = f[(f.model == m) & (f.format == fmt) & (f.task == task)]
                cells.append("--" if r.empty else num(float(r.fit.iloc[0])))
        rows.append(cells)
    return _tabular("l" + "r" * len(models) * len(tasks), header, rows, header2)


def table_protection(t, task="mmlu", dtype=None):
    dtype = dtype or _main_dtype(t.get("fit"))
    base = _sel(t.get("fit"), task=task, dtype=dtype)
    if base.empty:
        return None
    const = _sel(t.get("fit_constant_bits_protected"), task=task, dtype=dtype)
    tmr = _sel(t.get("fit_constant_bits_tmr_protected"), task=task, dtype=dtype)
    clamp = _sel(t.get("fit_clamp"), task=task, dtype=dtype)
    has_clamp = not clamp.empty

    def get(tab, m, fmt):
        r = tab[(tab.model == m) & (tab.format == fmt)] if not tab.empty else tab
        return math.nan if r.empty else float(r.fit.iloc[0])

    rows = []
    ncol = 5 + has_clamp
    for m in _models(base):
        rows.append(rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{\emph{{{model_tex(m)}}}}} \\")
        for fmt in _fmt_sorted(base[base.model == m].format.unique()):
            b = get(base, m, fmt)
            c, ct = get(const, m, fmt), get(tmr, m, fmt)
            cells = [FORMAT_TEX.get(fmt, fmt), num(b), num(c), num(ct)]
            if has_clamp:
                cells.append(num(get(clamp, m, fmt)))
            cells.append("--" if not b or math.isnan(ct) else pct(1 - ct / b))
            rows.append(cells)
    header = ["Format", "None", "Const.", "Const.+TMR"] + (["Clamp"] if has_clamp else []) + \
        ["Removed (\\%)"]
    return _tabular("l" + "r" * (ncol - 1), header, rows)


def table_double(t):
    pos = t.get("avf_by_position")
    if pos is None or pos.empty or not pos.variant.str.contains("2bit").any():
        return None
    rows = []
    for m in _models(pos[pos.variant.str.contains("2bit")]):
        rows.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{model_tex(m)}}}}} \\")
        g = pos[(pos.model == m) & (pos.task == "mmlu") & (pos.dtype == _main_dtype(pos))]
        for fmt in _fmt_sorted(g[g.variant.str.contains("2bit")].format.unique()):
            c, b = g[(g.format == fmt) & g.variant.str.contains("2bit")][["class", "bit"]].iloc[0]
            cells = [FORMAT_TEX.get(fmt, fmt), f"{CLASS_TEX.get(c, c)}{b}"]
            for v in ("base", "2bit", "constant_tmr_2bit"):
                r = g[(g.format == fmt) & (g["class"] == c) & (g.bit == b) & (g.variant == v)]
                cells.append("--" if r.empty else
                             f"{pct(float(r.avf.iloc[0]))} ({int(r.fail.iloc[0])}/{int(r.n.iloc[0])})")
            rows.append(cells)
    header = ["Format", "Bit", "1-bit AVF (\\%)", "2-bit AVF (\\%)", "2-bit, protected (\\%)"]
    return _tabular("llrrr", header, rows)


def table_overhead(overhead):
    if overhead is None or overhead.empty:
        return None
    mode_tex = {"none": "none", "constant": "constant mask", "constant+tmr": "constant mask + TMR",
                "clamp": "clamp", "ceiling": "ceiling", "ceiling+tmr": "ceiling + TMR"}
    rows = []
    for fmt in ("int4", "mxfp4", "nvfp4"):
        for r in overhead[overhead.format == fmt].itertuples():
            rows.append([FORMAT_TEX.get(fmt, fmt), mode_tex.get(r.mode, r.mode), f"{r.ms:.3f}",
                         "--" if r.mode == "none" else f"{r.overhead_pct:+.0f}"])
    return _tabular("llrr", ["Format", "Read path", "ms", "Overhead (\\%)"], rows)


# ---------------------------------------------------------------- figures

def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
                         "xtick.labelsize": 5.5, "ytick.labelsize": 6, "legend.fontsize": 6,
                         "pdf.fonttype": 42, "font.family": "serif"})
    return plt


COLORS = ["#2a6fbb", "#d1603d", "#3f9c5a", "#8a5cb8"]


def fig_avf(pos, path, task="mmlu", dtype=None):
    """AVF per bit position, one row per format, models side by side. figure* width."""
    p = _sel(pos, variant="base", task=task, dtype=dtype or _main_dtype(pos))
    if p.empty:
        return False
    plt = _mpl()
    fmts = _fmt_sorted(p.format.unique())
    models = _models(p)
    fig, axes = plt.subplots(len(fmts), 1, figsize=(7.0, 1.15 * len(fmts) + 0.3), squeeze=False)
    w = 0.8 / len(models)
    for ax, fmt in zip(axes[:, 0], fmts):
        g = p[p.format == fmt]
        classes = sorted(g["class"].unique(),
                         key=lambda c: CLASS_ORDER.index(c) if c in CLASS_ORDER else 99)
        labels = [(c, b) for c in classes
                  for b in sorted(g[g["class"] == c].bit.unique(), reverse=True)]
        x = np.arange(len(labels))
        for i, m in enumerate(models):
            gm = g[g.model == m].set_index(["class", "bit"])
            y = np.array([gm.avf.get(lb, np.nan) for lb in labels], dtype=float)
            hi = np.array([gm.avf_hi.get(lb, np.nan) for lb in labels], dtype=float)
            lo = np.array([gm.avf_lo.get(lb, np.nan) for lb in labels], dtype=float)
            ax.bar(x + (i - (len(models) - 1) / 2) * w, np.nan_to_num(y), w,
                   yerr=np.vstack([np.nan_to_num(y - lo), np.nan_to_num(hi - y)]),
                   color=COLORS[i % len(COLORS)], error_kw={"elinewidth": 0.4, "capsize": 0},
                   label=model_tex(m))
        ax.set_xticks(x)
        ax.set_xticklabels([f"{CLASS_TEX.get(c, c)}{b}" for c, b in labels], rotation=90)
        ax.set_xlim(-0.6, len(labels) - 0.4)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("AVF")
        ax.text(0.005, 0.92, FORMAT_TEX.get(fmt, fmt), transform=ax.transAxes, fontweight="bold",
                va="top")
        bounds = np.cumsum([sum(1 for lb in labels if lb[0] == c) for c in classes])[:-1]
        for bnd in bounds:
            ax.axvline(bnd - 0.5, color="0.7", lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(loc="upper right", ncol=len(models), frameon=False)
    fig.tight_layout(h_pad=0.4)
    fig.savefig(path)
    plt.close(fig)
    return True


def fig_protection(curve, path, task="mmlu", dtype=None):
    c = _sel(curve, variant="base", task=task, dtype=dtype or _main_dtype(curve))
    if c.empty:
        return False
    plt = _mpl()
    models = _models(c)
    fig, axes = plt.subplots(1, len(models), figsize=(3.5 if len(models) == 1 else 7.0, 1.9),
                             squeeze=False, sharey=True)
    for ax, m in zip(axes[0], models):
        g = c[c.model == m]
        for i, fmt in enumerate(_fmt_sorted(g.format.unique())):
            s = g[g.format == fmt].sort_values("step")
            ax.step(s.protected_bits_per_weight, s.fit_left_share, where="post",
                    color=COLORS[i % len(COLORS)] if i < 4 else "0.4",
                    ls="-" if fmt not in FP else "--", lw=1, label=FORMAT_TEX.get(fmt, fmt))
        ax.set_xscale("symlog", linthresh=1e-3)
        ax.set_xlabel("protected bits per weight")
        ax.set_title(model_tex(m))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("FIT left (share)")
    axes[0, -1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


# ---------------------------------------------------------------- entry point

def _overhead(results_root):
    parts = [pd.read_csv(p) for p in sorted(glob.glob(os.path.join(results_root, "_overhead",
                                                                   "*.csv")))]
    return pd.concat(parts, ignore_index=True) if parts else None


def write(tables, results_root, out_dir):
    """Write numbers.tex, tables/*.tex and figures/*.pdf to out_dir (replaced). Returns the
    list of files written. Only a folder this function made before (it holds a marker file) or
    an empty one is replaced, so pointing it at a wrong folder cannot delete anything else."""
    if os.path.isdir(out_dir) and os.listdir(out_dir):
        if not os.path.exists(os.path.join(out_dir, MARKER)):
            raise FileExistsError(f"{out_dir} exists and was not made by scalebit.paper; "
                                  "choose an empty or new folder")
        shutil.rmtree(out_dir)
    os.makedirs(os.path.join(out_dir, "tables"))
    os.makedirs(os.path.join(out_dir, "figures"))
    t = tables
    oh = _overhead(results_root)
    written = []

    def put(name, text):
        if text:
            p = os.path.join(out_dir, "tables", name + ".tex")
            with open(p, "w") as f:
                f.write("% Generated by scalebit.paper -- do not edit.\n" + text)
            written.append(p)

    put("tab_fit", table_fit(t.get("fit")))
    put("tab_fit_no_near_tie", table_fit(t.get("fit_no_near_tie")))
    put("tab_fit_bf16", table_fit(t.get("fit"), dtype="bfloat16"))
    put("tab_fit_arc", table_fit(t.get("fit"), task="arc"))
    put("tab_fit_gsm8k", table_fit(t.get("fit"), task="gsm8k"))
    put("tab_metadata", table_metadata(t.get("fit")))
    put("tab_persistent", table_persistent(t.get("persistent")))
    put("tab_dtype", table_dtype(t))
    put("tab_tasks", table_tasks(t.get("fit")))
    put("tab_protection", table_protection(t))
    put("tab_double", table_double(t))
    put("tab_overhead", table_overhead(oh))
    for name, fn, src in (("fig_avf", fig_avf, "avf_by_position"),
                          ("fig_protection", fig_protection, "protection_curve")):
        p = os.path.join(out_dir, "figures", name + ".pdf")
        if src in t and fn(t[src], p):
            written.append(p)
    p = os.path.join(out_dir, "numbers.tex")
    with open(p, "w") as f:
        from .analysis import load
        f.write(_numbers(t, oh, load(results_root)).tex())
    written.append(p)
    env = t.get("environment")
    with open(os.path.join(out_dir, MARKER), "w") as f:
        f.write("written by scalebit.paper.write; the whole folder is replaced on the next run\n")
        if env is not None and not env.empty:
            f.write(f"runs: {len(env)}, trials: {int(env.trials.sum())}, "
                    f"scalebit: {sorted(env.scalebit.unique())}, gpu: {sorted(env.gpu.unique())}\n")
    print(f"{len(written)} paper files written to {out_dir}")
    return written


def build(inputs, paper_dir, work_dir=None):
    """Zips and/or result folders -> merged results, analysis tables, paper files.

    A zip is what packages.export() wrote; a folder is a results root that holds main/.
    The merged copy goes to work_dir (default: <folder of the first input>/_merged), which is
    replaced. Returns the analysis tables."""
    from . import analysis
    from .packages import collect
    if not inputs:
        raise ValueError("no inputs")
    work_dir = work_dir or os.path.join(os.path.dirname(os.path.abspath(inputs[0])), "_merged")
    shutil.rmtree(work_dir, ignore_errors=True)
    zips = [x for x in inputs if x.endswith(".zip")]
    main = collect(zips, work_dir) if zips else os.path.join(work_dir, "main")
    os.makedirs(main, exist_ok=True)
    for d in inputs:
        if d.endswith(".zip"):
            continue
        src = os.path.join(d, "main") if os.path.isdir(os.path.join(d, "main")) else d
        for name in os.listdir(src):
            dst = os.path.join(main, name)
            if os.path.isdir(os.path.join(src, name)) and not os.path.exists(dst):
                shutil.copytree(os.path.join(src, name), dst)
    for p in sorted(glob.glob(os.path.join(work_dir, "STATUS_*.csv"))):
        st = pd.read_csv(p)
        todo = st[st.state != "done"]
        print(f"{os.path.basename(p)}: {len(st) - len(todo)}/{len(st)} runs done")
        for r in todo.itertuples():
            print(f"    {r.state:6s} {r.run}")
    for r in analysis.load(main):
        i = r["info"]
        if i["task"] in ("mmlu", "arc") and not (i.get("task_info") or {}).get("dataset"):
            raise ValueError(f"{r['dir']}: {i['task']} results without task_info come from code "
                             "before v3.0.0 (tinyMMLU); leave them out of the paper")
    tables = analysis.report(main)
    write(tables, main, os.path.join(paper_dir, "results"))
    return tables


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("inputs", nargs="+", help="package zips and/or result folders")
    ap.add_argument("--paper", required=True, help="paper folder (results/ is written inside)")
    ap.add_argument("--work", help="where to merge (default: <first input folder>/_merged)")
    a = ap.parse_args(argv)
    build(a.inputs, a.paper, a.work)


if __name__ == "__main__":
    main()
