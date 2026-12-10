"""Turn trial CSVs into AVF, FIT and protection-cost tables.

Definitions
    AVF of a bit position   share of trials whose answer differs from golden (sdc + visible)
    relative FIT per weight sum over classes and positions of (fields per weight) x AVF;
                            the raw per-bit upset rate is assumed equal for every format
    metadata FIT share      metadata part of that sum
    protection curve        protect bit positions in order of AVF; x = protected bits per weight,
                            y = FIT left
Intervals are 95% Clopper-Pearson. Positions with zero failures still get an upper bound,
which is what the pessimistic ("_hi") columns use.

Every table carries a `variant` column: "base" for the main measurement, otherwise the run's
protection and/or fault mode (e.g. "clamp", "2bit", "constant_tmr_2bit"). Variant runs usually
cover only a few bit positions; `fit_with_variant` puts their AVF in place of the base AVF of
those positions and keeps the base AVF everywhere else.

Near-tie questions (MMLU golden margin below NEAR_TIE between the two best letters) flip on
almost any perturbation. Tables with the suffix `_no_near_tie` leave those trials out.
"""

import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import beta

FAIL = ("sdc", "visible")
KEYS = ["model", "task", "format", "dtype", "variant"]
NEAR_TIE = 0.1


def clopper_pearson(k, n, alpha=0.05):
    lo = beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def load(results_root):
    """One entry per result folder: its last run_info and all its trials."""
    runs = []
    for info_path in sorted(glob.glob(os.path.join(results_root, "**", "run_info.json"),
                                      recursive=True)):
        d = os.path.dirname(info_path)
        with open(info_path) as f:
            info = json.load(f)[-1]
        parts = [pd.read_csv(p) for p in sorted(glob.glob(os.path.join(d, "trials_*.csv")))]
        if not parts:
            continue
        df = pd.concat(parts, ignore_index=True)
        df = df[df.status == "ok"]
        # two Colab sessions on the same Drive folder append the same trials; count each once
        n0 = len(df)
        df = df.drop_duplicates(subset=["bit_class", "bit", "t"], keep="first")
        if len(df) < n0:
            print(f"WARNING: {n0 - len(df)} duplicate trials dropped in {d}")
        const = None
        if os.path.exists(os.path.join(d, "constant_bits.json")):
            with open(os.path.join(d, "constant_bits.json")) as f:
                const = json.load(f)
        margin = {}
        if os.path.exists(os.path.join(d, "golden.jsonl")):
            with open(os.path.join(d, "golden.jsonl")) as f:
                for line in f:
                    if line.strip():
                        try:
                            g = json.loads(line)
                        except json.JSONDecodeError:  # cut-off last line of an unfinished run
                            continue
                        margin[g["qid"]] = g.get("margin")
        runs.append({"dir": d, "info": info, "trials": df, "constant_bits": const,
                     "margin": margin})
    return runs


def variant_of(info):
    parts = []
    prot = info.get("protection", "none") or "none"
    if prot != "none":
        parts.append(prot.replace("+", "_"))
    if info.get("fault", "single") == "double":
        parts.append("2bit")
    if info.get("site", "any") == "nan":
        parts.append("nan")
    if info.get("target", "layers") == "head":
        parts.append("head")
    return "_".join(parts) or "base"


def near_tie_qids(run, threshold=NEAR_TIE):
    return {q for q, m in run.get("margin", {}).items() if m is not None and m < threshold}


def _key(info):
    return {"model": info["model_id"].split("/")[-1], "task": info["task"],
            "format": info["format_name"], "dtype": info["dtype"], "variant": variant_of(info)}


def environment(runs):
    rows = []
    for r in runs:
        i = r["info"]
        rows.append({**_key(i), "gpu": i["gpu"], "scalebit": i["scalebit"],
                     "commit": i.get("git_commit"), "torch": i["torch"],
                     "transformers": i.get("transformers"), "trials": len(r["trials"])})
    df = pd.DataFrame(rows)
    for col in ("gpu", "scalebit", "commit"):
        if df[col].nunique() > 1:
            print(f"WARNING: results come from different {col} values: {sorted(df[col].unique())}")
    return df


TMR_CLASSES = ("tensor_scale",)


def _protect(df, const, tmr=False):
    """Trials whose flipped bit is constant in its layer count as masked: a decoder that forces
    known-constant bits back to their value corrects exactly these flips. With `tmr`, flips in
    a class kept in three copies (the NVFP4 tensor scale) are outvoted and also count as masked.
    Only single-bit trials can be corrected this way after the fact; double-bit trials need a
    run with protection on (a partly corrected word is a different fault)."""
    if not const and not tmr:
        return df
    const = const or {}
    single = df["bit2"].isna() | (df["bit2"].astype(str) == "") if "bit2" in df else \
        pd.Series(True, index=df.index)

    def fixed(c, L, b):
        layers = const.get(c)
        return bool(layers) and L < len(layers) and str(b) in layers[L]

    hit = [s and (fixed(c, L, b) or (tmr and c in TMR_CLASSES))
           for s, c, L, b in zip(single, df.bit_class, df.layer, df.bit)]
    df = df.copy()
    df.loc[hit, "outcome"] = "masked"
    return df


def avf_by_position(runs, protected=False, tmr=False, drop_near_tie=False):
    rows = []
    for r in runs:
        i, df = r["info"], r["trials"]
        if protected or tmr:
            df = _protect(df, r.get("constant_bits") if protected else None, tmr=tmr)
        if drop_near_tie:
            df = df[~df.qid.isin(near_tie_qids(r))]
        for (cls, b), g in df.groupby(["bit_class", "bit"]):
            n = len(g)
            k = int(g.outcome.isin(FAIL).sum())
            lo, hi = clopper_pearson(k, n)
            rows.append({**_key(i), "class": cls, "bit": int(b), "word_bit": int(g.word_bit.iloc[0]),
                         "role": g.bit_role.iloc[0], "n": n, "fail": k,
                         "sdc": int((g.outcome == "sdc").sum()),
                         "visible": int((g.outcome == "visible").sum()),
                         "benign": int((g.outcome == "benign").sum()),
                         "avf": k / n, "avf_lo": lo, "avf_hi": hi,
                         "fields_per_weight": i["fields"][cls] / i["n_weights"],
                         "metadata": cls in i["metadata_classes"]})
    return pd.DataFrame(rows)


def avf_by_class(pos):
    """Class AVF and its interval from the pooled counts. Every bit position of a class gets the
    same number of trials and holds the same number of bits, so the pooled share equals the
    bit-weighted average, and one Clopper-Pearson interval on the pooled counts is valid
    (and much tighter than adding up per-position bounds)."""
    keys = KEYS + ["class"]
    out = pos.groupby(keys).agg(n=("n", "sum"), fail=("fail", "sum"), sdc=("sdc", "sum"),
                                visible=("visible", "sum"), benign=("benign", "sum"),
                                positions=("bit", "count"),
                                fields_per_weight=("fields_per_weight", "first"),
                                metadata=("metadata", "first")).reset_index()
    ci = [clopper_pearson(int(k), int(n)) for k, n in zip(out.fail, out.n)]
    out["avf"] = out.fail / out.n
    out["avf_lo"] = [c[0] for c in ci]
    out["avf_hi"] = [c[1] for c in ci]
    out["bits_per_weight"] = out.fields_per_weight * out.positions
    out["visible_share"] = np.where(out.fail > 0, out.visible / out.fail.clip(lower=1), np.nan)
    return out


def fit_table(pos):
    cls = avf_by_class(pos)
    cls = cls.assign(fit=cls.bits_per_weight * cls.avf, fit_lo=cls.bits_per_weight * cls.avf_lo,
                     fit_hi=cls.bits_per_weight * cls.avf_hi)
    keys = KEYS
    rows = []
    for k, g in cls.groupby(keys):
        meta, elem = g[g.metadata], g[~g.metadata]
        total = g.fit.sum()
        row = dict(zip(keys, k))
        row.update({
            "bits_per_weight": float(g.bits_per_weight.sum()),
            "fit": total, "fit_lo": g.fit_lo.sum(), "fit_hi": g.fit_hi.sum(),
            "metadata_bit_share": float(meta.bits_per_weight.sum() / g.bits_per_weight.sum()),
            "metadata_fit_share": meta.fit.sum() / total if total > 0 else np.nan,
            # pessimistic for the claim "metadata dominates": elements at their upper bound
            "metadata_fit_share_min": meta.fit.sum() / (meta.fit.sum() + elem.fit_hi.sum())
            if len(meta) and (meta.fit.sum() + elem.fit_hi.sum()) > 0 else np.nan,
        })
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    base = df[df.format.isin(["fp16", "bf16", "fp32"])].set_index(
        ["model", "task", "dtype", "variant"])
    # against the FP baseline of the same variant, else the unprotected base FP run
    def ref(r, col):
        for v in (r.variant, "base"):
            x = base[col].get((r.model, r.task, r.dtype, v), np.nan)
            if not (isinstance(x, float) and np.isnan(x)):
                return x
        return np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        df["fit_vs_fp"] = [r.fit / ref(r, "fit") for r in df.itertuples()]
        # pessimistic ratio: this format at its upper bound against the baseline at its lower
        # bound
        df["fit_vs_fp_worst"] = [r.fit_hi / ref(r, "fit_lo") for r in df.itertuples()]
    return df


def fit_with_variant(pos, variant):
    """FIT of the base runs with the AVF of the positions a variant run covered replaced by the
    variant's AVF (e.g. clamp measured on the metadata bits only). Positions the variant did not
    cover keep their base AVF; rows are labelled with the variant."""
    base = pos[pos.variant == "base"]
    var = pos[pos.variant == variant]
    if var.empty:
        return pd.DataFrame()
    k = ["model", "task", "format", "dtype", "class", "bit"]
    covered = set(map(tuple, var[k].values))
    have = {tuple(x[:4]) for x in covered}
    keep = base[[tuple(x) not in covered and tuple(x[:4]) in have for x in base[k].values]]
    mixed = pd.concat([keep, var], ignore_index=True).assign(variant=variant)
    return fit_table(mixed)


def protection_comparison(runs):
    """Per bit position that some variant covered: AVF with no protection, with constant-bit
    protection (from the base trials), and in each variant run (paired seeds)."""
    pos = avf_by_position(runs)
    prot = avf_by_position([r for r in runs if variant_of(r["info"]) == "base"], protected=True,
                           tmr=True)
    k = ["model", "task", "format", "dtype", "class", "bit"]
    var = pos[pos.variant != "base"]
    if var.empty:
        return pd.DataFrame()
    out = pos[pos.variant == "base"][k + ["role", "n", "fail", "avf"]].rename(
        columns={"n": "n_base", "fail": "fail_base", "avf": "avf_base"})
    p = prot[k + ["fail", "avf"]].rename(columns={"fail": "fail_constant_tmr",
                                                  "avf": "avf_constant_tmr"})
    out = out.merge(p, on=k, how="left")
    for v, g in var.groupby("variant"):
        g = g[k + ["n", "fail", "avf"]].rename(columns={"n": f"n_{v}", "fail": f"fail_{v}",
                                                         "avf": f"avf_{v}"})
        out = out.merge(g, on=k, how="left")
    cols = [c for c in out.columns if c.startswith("n_") and c != "n_base"]
    return out[out[cols].notna().any(axis=1)].reset_index(drop=True)


def se_amplification(pos):
    """Per-bit AVF of a metadata class over the per-bit AVF of the element class."""
    cls = avf_by_class(pos)
    rows = []
    for k, g in cls.groupby(KEYS):
        el = g[g["class"] == "element"]
        if el.empty:
            continue
        e, e_hi = float(el.avf.iloc[0]), float(el.avf_hi.iloc[0])
        for r in g[g.metadata].rename(columns={"class": "cls"}).itertuples():
            rows.append({**dict(zip(KEYS, k)),
                         "metadata": r.cls, "se_amp": r.avf / e if e > 0 else np.nan,
                         "se_amp_min": r.avf / e_hi if e_hi > 0 else np.nan})
    return pd.DataFrame(rows)


def protection_curve(pos):
    """Greedy: protect the highest-AVF bit positions first (their FIT per protected bit is the
    AVF itself). Cost = protected stored bits per weight; a concrete scheme (parity, duplication,
    range check) scales this cost, the order stays the same."""
    rows = []
    for k, g in pos[pos.variant == "base"].groupby(KEYS):
        g = g.assign(fit=g.fields_per_weight * g.avf).sort_values("avf", ascending=False)
        total = g.fit.sum()
        cost, left = 0.0, total
        rows.append({**dict(zip(KEYS, k)), "step": 0,
                     "protected": "", "protected_bits_per_weight": 0.0, "fit_left": total,
                     "fit_left_share": 1.0})
        for step, r in enumerate(g.rename(columns={"class": "cls"}).itertuples(), 1):
            if r.fit <= 0:
                break
            cost += r.fields_per_weight
            left -= r.fit
            rows.append({**dict(zip(KEYS, k)), "step": step,
                         "protected": f"{r.cls}:b{r.bit}", "protected_bits_per_weight": cost,
                         "fit_left": max(left, 0.0),
                         "fit_left_share": max(left, 0.0) / total if total > 0 else np.nan})
    return pd.DataFrame(rows)


def near_tie_table(runs, threshold=NEAR_TIE):
    rows = []
    for r in runs:
        q = sorted(near_tie_qids(r, threshold))
        if r["margin"] and any(m is not None for m in r["margin"].values()):
            rows.append({**_key(r["info"]), "near_tie_questions": len(q),
                         "qids": " ".join(map(str, q)),
                         "trials_on_near_tie": int(r["trials"].qid.isin(q).sum()),
                         "trials": len(r["trials"])})
    return pd.DataFrame(rows)


def persistent_table(results_root):
    """One row per persistent-fault experiment: how many questions one flip breaks."""
    rows = []
    for p in sorted(glob.glob(os.path.join(results_root, "**", "persistent_*.csv"), recursive=True)):
        df = pd.read_csv(p)
        df = df[df.status == "ok"].drop_duplicates(subset=["fault"], keep="first")
        if df.empty:
            continue
        with open(os.path.join(os.path.dirname(p), "run_info.json")) as f:
            info = json.load(f)[-1]
        broken = (df.sdc + df.visible) / df.questions
        rows.append({**_key(info), "class": df.bit_class.iloc[0], "bit": int(df.bit.iloc[0]),
                     "faults": len(df), "mean_share_broken": broken.mean(),
                     "faults_breaking_all": int((broken >= 0.99).sum()),
                     "faults_breaking_none": int((broken == 0).sum()),
                     "mean_accuracy_faulty": (df.faulty_correct / df.questions).mean(),
                     "accuracy_golden": (df.golden_correct / df.questions).mean()})
    return pd.DataFrame(rows)


def report(results_root, out_dir=None, plots=True):
    out_dir = out_dir or os.path.join(results_root, "analysis")
    os.makedirs(out_dir, exist_ok=True)
    runs = load(results_root)
    if not runs:
        raise FileNotFoundError(f"no results under {results_root}")
    tables = {"environment": environment(runs)}
    pos = avf_by_position(runs)
    base_runs = [r for r in runs if variant_of(r["info"]) == "base"]
    pos_base = pos[pos.variant == "base"]
    nt = avf_by_position(base_runs, drop_near_tie=True)
    tables.update({"avf_by_position": pos, "avf_by_class": avf_by_class(pos),
                   "fit": fit_table(pos_base), "se_amplification": se_amplification(pos_base),
                   "protection_curve": protection_curve(pos),
                   "fit_constant_bits_protected": fit_table(avf_by_position(base_runs,
                                                                            protected=True)),
                   "fit_constant_bits_tmr_protected": fit_table(
                       avf_by_position(base_runs, protected=True, tmr=True)),
                   "avf_by_position_no_near_tie": nt,
                   "fit_no_near_tie": fit_table(nt),
                   "fit_constant_bits_tmr_protected_no_near_tie": fit_table(
                       avf_by_position(base_runs, protected=True, tmr=True,
                                       drop_near_tie=True)),
                   "near_tie_questions": near_tie_table(base_runs),
                   "protection_comparison": protection_comparison(runs),
                   "persistent": persistent_table(results_root)})
    for v in sorted(set(pos.variant) - {"base"}):
        if "2bit" not in v:  # a 2-bit fault is another fault model, not a protected FIT
            tables[f"fit_{v}"] = fit_with_variant(pos, v)
    for name, df in tables.items():
        df.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
    if plots:
        _plots(pos_base, tables["protection_curve"], out_dir)
    print(f"tables written to {out_dir}")
    return tables


def _plots(pos, curve, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for k, g in pos.groupby(KEYS):
        classes = list(dict.fromkeys(g["class"]))
        fig, axes = plt.subplots(1, len(classes), figsize=(4 * len(classes), 3), squeeze=False)
        for ax, cls in zip(axes[0], classes):
            c = g[g["class"] == cls].sort_values("bit")
            err = np.vstack([c.avf - c.avf_lo, c.avf_hi - c.avf])
            ax.bar(c.bit, c.avf, yerr=err, color="#4c72b0", capsize=2)
            ax.set_title(cls)
            ax.set_xlabel("bit position")
            ax.set_ylim(0, 1)
        axes[0][0].set_ylabel("AVF")
        fig.suptitle(" / ".join(k))
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "avf_" + "_".join(k) + ".png"), dpi=130)
        plt.close(fig)
    for k, g in curve.groupby(["model", "task", "dtype"]):
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for fmt, c in g.groupby("format"):
            ax.step(c.protected_bits_per_weight, c.fit_left_share, where="post", label=fmt)
        ax.set_xscale("symlog", linthresh=1e-3)
        ax.set_xlabel("protected bits per weight")
        ax.set_ylabel("FIT left (share)")
        ax.legend()
        ax.set_title(" / ".join(k))
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "protection_" + "_".join(k) + ".png"), dpi=130)
        plt.close(fig)
