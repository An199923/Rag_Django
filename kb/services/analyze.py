"""Statistical analysis for the RAG study (automated metrics only).
Usage:  python analyze_runs.py pilot1.csv --default-size 500 --default-k 5 --out results
Input:  the CSV written by `manage.py export_runs`.
Output: tables (CSV), charts (PNG) and results/summary.md with every test, n, statistic, p-value and effect size.
Install: pip install pandas scipy numpy matplotlib
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd
from scipy import stats

QUALITY = ["faithfulness", "answer_relevance", "correctness_auto", "context_relevance", "precision_auto"]
TIMING = ["retrieval_ms", "generation_ms", "total_ms"]
RNG = np.random.default_rng(42)
LOG = []


def say(text=""):
    print(text)
    LOG.append(text)


def condition(row):
    return "LLM-only" if row["mode"] == "llm" else f"RAG size={int(row['chunk_size'])} k={int(row['top_k'])}"


def holm(pvals):
    """Holm-Bonferroni adjusted p-values."""
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj


def boot_ci(diff, stat=np.mean, n=5000):
    boots = [stat(RNG.choice(diff, len(diff), replace=True)) for _ in range(n)]
    return np.percentile(boots, [2.5, 97.5])


def rank_biserial(diff):
    d = diff[diff != 0]
    if len(d) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(d))
    wp, wm = ranks[d > 0].sum(), ranks[d < 0].sum()
    return (wp - wm) / (wp + wm)


def paired(a, b, label_a, label_b, metric, min_n=5):
    """Compare two conditions on the same questions. Chooses t-test or Wilcoxon by normality of the differences."""
    df = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    n = len(df)
    if n < min_n:
        say(f"- {metric}: {label_a} vs {label_b}: only n={n} paired questions, skipped.")
        return None
    diff = (df["b"] - df["a"]).to_numpy()
    normal = n >= 8 and stats.shapiro(diff).pvalue > 0.05 if np.ptp(diff) > 0 else False
    lo, hi = boot_ci(diff)
    if normal:
        res = stats.ttest_rel(df["b"], df["a"])
        test, stat, p = "paired t-test", res.statistic, res.pvalue
        eff = f"Cohen's dz={diff.mean() / diff.std(ddof=1):.2f}"
    else:
        try:
            res = stats.wilcoxon(df["b"], df["a"])
            test, stat, p = "Wilcoxon signed-rank", res.statistic, res.pvalue
        except ValueError:
            test, stat, p = "Wilcoxon signed-rank (all differences zero)", float("nan"), 1.0
        eff = f"rank-biserial r={rank_biserial(diff):.2f}"
    say(f"- {metric}: {label_b} minus {label_a}: n={n}, mean difference={diff.mean():+.3f} "
        f"(95% bootstrap CI {lo:+.3f} to {hi:+.3f}), {test}, statistic={stat:.3f}, p={p:.4f}, {eff}"
        f"{'  ** significant at 0.05' if p < 0.05 else ''}")
    return dict(metric=metric, a=label_a, b=label_b, n=n, mean_diff=diff.mean(), ci_low=lo, ci_high=hi,
                test=test, statistic=stat, p=p, effect=eff)


def friedman_block(wide, metric, factor):
    wide = wide.dropna()
    n, k = wide.shape
    if n < 5 or k < 3:
        say(f"- {metric}: {factor}: only {n} complete questions across {k} levels, skipped.")
        return None
    chi2, p = stats.friedmanchisquare(*[wide[c] for c in wide.columns])
    w = chi2 / (n * (k - 1))
    say(f"- {metric} across {factor}: n={n} questions, {k} levels, Friedman chi2={chi2:.3f}, p={p:.4f}, "
        f"Kendall's W={w:.3f}{'  ** significant at 0.05' if p < 0.05 else ''}")
    say("    medians: " + ", ".join(f"{c}={wide[c].median():.3g}" for c in wide.columns))
    pairs = list(itertools.combinations(wide.columns, 2))
    ps, rows = [], []
    for x, y in pairs:
        d = (wide[y] - wide[x]).to_numpy()
        try:
            ps.append(stats.wilcoxon(wide[y], wide[x]).pvalue)
        except ValueError:
            ps.append(1.0)
        rows.append((x, y, d.mean()))
    adj = holm(np.array(ps))
    for (x, y, md), pr, pa in zip(rows, ps, adj):
        if pa < 0.05:
            say(f"    post-hoc (Holm): {x} vs {y}: mean diff {md:+.3f}, p={pr:.4f}, adjusted p={pa:.4f}")
    return dict(metric=metric, factor=factor, n=n, chi2=chi2, p=p, kendall_w=w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--default-size", type=int, default=500)
    ap.add_argument("--default-k", type=int, default=5)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    for enc in ("utf-8-sig", "cp1252", "latin1"):
        try:
            raw = pd.read_csv(args.csv, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    n_all = len(raw)
    err = raw["error"].fillna("").astype(str).str.len() > 0
    raw = raw[~err].copy()
    say(f"# Analysis of {args.csv}")
    say(f"Runs in file: {n_all}; runs with an error (excluded): {int(err.sum())}; analysed: {len(raw)}")
    raw["cond"] = raw.apply(condition, axis=1)
    metrics = [m for m in QUALITY + TIMING if m in raw.columns and raw[m].notna().any()]
    missing = [m for m in QUALITY if m in raw.columns and raw[m].notna().sum() == 0]
    if missing:
        say(f"Columns with no scores yet: {', '.join(missing)}")

    cell = raw.groupby(["question_id", "cond"])[metrics].mean().reset_index()
    say(f"Questions: {cell['question_id'].nunique()}; conditions: {cell['cond'].nunique()}; "
        f"repetitions per cell: {raw.groupby(['question_id', 'cond']).size().max()}")
    say("\n## Scored questions per condition (metric: faithfulness)")
    if "faithfulness" in cell:
        for c, k in cell.dropna(subset=["faithfulness"]).groupby("cond")["question_id"].nunique().items():
            say(f"- {c}: {k} questions scored")

    rows = []
    for c, g in cell.groupby("cond"):
        for m in metrics:
            v = g[m].dropna()
            if len(v):
                rows.append(dict(condition=c, metric=m, n=len(v), mean=v.mean(), sd=v.std(ddof=1) if len(v) > 1 else np.nan,
                                 median=v.median(), min=v.min(), max=v.max()))
    desc = pd.DataFrame(rows)
    desc.to_csv(f"{args.out}/descriptive_statistics.csv", index=False)
    say("\n## Descriptive statistics (mean, SD, median per condition) -> descriptive_statistics.csv")

    wide = lambda m: cell.pivot(index="question_id", columns="cond", values=m)
    base = f"RAG size={args.default_size} k={args.default_k}"
    results = []

    # ---- RQ1
    say(f"\n## RQ1 / H01-H02: LLM-only vs RAG baseline ({base})")
    for m in [x for x in ["faithfulness", "answer_relevance", "correctness_auto"] if x in metrics]:
        w = wide(m)
        if "LLM-only" in w and base in w:
            r = paired(w["LLM-only"], w[base], "LLM-only", base, m)
            if r:
                results.append(r)
    if "total_ms" in metrics:
        w = wide("total_ms")
        if "LLM-only" in w and base in w:
            r = paired(w["LLM-only"], w[base], "LLM-only", base, "total_ms")
            if r:
                results.append(r)

    # ---- RQ2
    say(f"\n## RQ2 / H03: chunk size (Top-K fixed at {args.default_k})")
    sizes = sorted(int(c.split("size=")[1].split()[0]) for c in cell["cond"].unique()
                   if c.startswith("RAG") and c.endswith(f"k={args.default_k}"))
    for m in [x for x in ["context_relevance", "precision_auto", "faithfulness", "correctness_auto", "answer_relevance"] if x in metrics]:
        w = wide(m)[[f"RAG size={s} k={args.default_k}" for s in sizes if f"RAG size={s} k={args.default_k}" in wide(m)]]
        r = friedman_block(w, m, "chunk size")
        if r:
            results.append(r)

    # ---- RQ3
    say(f"\n## RQ3 / H04: Top-K (chunk size fixed at {args.default_size})")
    ks = sorted(int(c.split("k=")[1]) for c in cell["cond"].unique()
                if c.startswith(f"RAG size={args.default_size} "))
    for m in [x for x in ["faithfulness", "correctness_auto", "answer_relevance", "context_relevance", "precision_auto", "total_ms", "retrieval_ms"] if x in metrics]:
        w = wide(m)
        cols = [f"RAG size={args.default_size} k={k}" for k in ks if f"RAG size={args.default_size} k={k}" in w]
        r = friedman_block(w[cols], m, "Top-K")
        if r:
            results.append(r)

    # ---- RQ4
    say("\n## RQ4 / H05: context relevance vs faithfulness (RAG runs, one value per question and condition)")
    rag = cell[cell["cond"].str.startswith("RAG")][["context_relevance", "faithfulness"]].dropna() if "context_relevance" in cell else pd.DataFrame()
    if len(rag) >= 8:
        rho, p = stats.spearmanr(rag["context_relevance"], rag["faithfulness"])
        boots = [stats.spearmanr(*rag.sample(len(rag), replace=True, random_state=int(RNG.integers(1e9))).T.values)[0] for _ in range(1000)]
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        say(f"- Spearman rho={rho:.3f} (95% bootstrap CI {lo:.3f} to {hi:.3f}), n={len(rag)}, p={p:.4f}"
            f"{'  ** significant at 0.05' if p < 0.05 else ''}")
        say("  Note: observations from the same question are not independent; treat the p-value as approximate.")
        results.append(dict(metric="context_relevance~faithfulness", n=len(rag), rho=rho, p=p))
    else:
        say(f"- Not enough scored RAG rows (n={len(rag)}).")

    pd.DataFrame([r for r in results if "test" in r]).to_csv(f"{args.out}/paired_tests.csv", index=False)
    pd.DataFrame([r for r in results if "chi2" in r]).to_csv(f"{args.out}/friedman_tests.csv", index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for m in [x for x in ["faithfulness", "answer_relevance", "correctness_auto", "context_relevance", "total_ms"] if x in metrics]:
            d = desc[desc["metric"] == m].sort_values("condition")
            if d.empty:
                continue
            err_bar = 1.96 * d["sd"].fillna(0) / np.sqrt(d["n"])
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.bar(d["condition"], d["mean"], yerr=err_bar, capsize=3, color="#2f6fed")
            ax.set_ylabel(m.replace("_", " ") + (" (ms)" if m.endswith("_ms") else " (1-5)"))
            ax.set_title(f"{m.replace('_', ' ')}: mean with 95% CI")
            plt.xticks(rotation=35, ha="right")
            plt.tight_layout()
            fig.savefig(f"{args.out}/chart_{m}.png", dpi=200)
            plt.close(fig)
        for kind, m in [("latency", "total_ms")]:
            if m in raw.columns:
                order = sorted(raw["cond"].unique())
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.boxplot([raw.loc[raw["cond"] == c, m] / 1000 for c in order], showfliers=True)
                ax.set_xticks(range(1, len(order) + 1))
                ax.set_xticklabels(order)
                ax.set_ylabel("total response time (s)")
                plt.xticks(rotation=35, ha="right")
                plt.tight_layout()
                fig.savefig(f"{args.out}/chart_{kind}_boxplot.png", dpi=200)
                plt.close(fig)
    except Exception as e:
        say(f"(charts skipped: {e})")

    open(f"{args.out}/summary.md", "w", encoding="utf-8").write("\n".join(LOG))
    print(f"\nSaved tables, charts and summary.md in {args.out}/")


if __name__ == "__main__":
    main()