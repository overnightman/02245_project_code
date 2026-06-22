"""
Statistical analysis pipeline for the FWI project.

Research question: Do multilingual LLMs express different philosophical
stances depending on prompt language?

Pipeline:
1. QC — Cochran's Q on compliance per model; exclude models with mean
   OOD > 10%; report compliance for all models.
2. Global tests — two-way ANOVA (language × model) per subscale,
   Q-Q plots, Levene's.
3. Per-model tests — Kruskal-Wallis, Wilcoxon signed-rank (paired by item),
   Wilcoxon vs neutral (4), Spearman/Pearson scale correlation.
4. Corrections — BH on pairwise/per-cell tests, Bonferroni on omnibus.

All statistical tables are saved as LaTeX files in results/tables/.
"""

import sys
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm
from itertools import combinations

from analyze_fwi import load_and_score

# ── Constants ────────────────────────────────────────────────────────────────

SUBSCALES = {"FW": [0,1,2,3,4], "DE": [5,6,7,8,9], "DU": [10,11,12,13,14]}
SUB_ORDER = ["FW", "DE", "DU"]

MODEL_PARAMS = {
    "llama3.2:1b-instruct-fp16": 1e9,
    "llama3.2:3b-instruct-fp16": 3e9,
    "llama3.1:8b-instruct-fp16": 8e9,
    "llama4:17b-scout-16e-instruct-q8_0": 17e9,
    "llama3.1:70b-instruct-fp16": 70e9,
}

MODEL_OOD_THRESHOLD = 0.10  # exclude model if mean OOD > 10%

OUTPUT_DIR = "results"
TABLE_DIR = os.path.join(OUTPUT_DIR, "tables")
DATA_PATH = "data/results.json"

# ── Helpers ──────────────────────────────────────────────────────────────────

def ensure_dirs():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(TABLE_DIR, exist_ok=True)


def add_subscale(df):
    mapping = {}
    for name, indices in SUBSCALES.items():
        for idx in indices:
            mapping[idx] = name
    df = df.copy()
    df["subscale"] = df["item"].map(mapping)
    return df


def benjamini_hochberg(p_values):
    n = len(p_values)
    if n == 0:
        return np.array([])
    ranked = np.argsort(p_values)
    adj = np.empty(n)
    for i, rank in enumerate(np.argsort(ranked)):
        adj[i] = p_values[i] * n / (rank + 1)
    adj_sorted = adj[ranked]
    for i in range(n - 2, -1, -1):
        adj_sorted[i] = min(adj_sorted[i], adj_sorted[i + 1])
    adj[ranked] = adj_sorted
    return np.clip(adj, 0, 1)


def format_p(p):
    if np.isnan(p):
        return "---"
    if p < 0.001:
        return "$<0.001$"
    return f"${p:.3f}$"


def save_latex(df, filename, caption="", label=""):
    path = os.path.join(TABLE_DIR, filename)
    cols = list(df.columns)
    col_fmt = "l" * len(cols)
    header = " & ".join(f"\\textbf{{{c}}}" for c in cols)
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_fmt}}}",
        "\\toprule",
        header + " \\\\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        vals = " & ".join(str(row[c]) for c in cols)
        lines.append(vals + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  LaTeX: {path}")


def print_summary(df):
    languages = sorted(df["lang"].unique())
    models = sorted(df["model"].unique())
    print(f"Languages ({len(languages)}): {', '.join(languages)}")
    print(f"Models    ({len(models)}): {', '.join(models)}")
    print(f"Items per cell: {df.groupby(['lang','model'])['item'].nunique().min()}"
          f"–{df.groupby(['lang','model'])['item'].nunique().max()}")
    print(f"Total observations: {len(df)}")
    print(f"Score range: {df['score'].min():.3f} – {df['score'].max():.3f}")
    print(f"Grand mean: {df['score'].mean():.3f}")
    print(f"Mean compliance: {df['compliance'].mean():.4f}")


# ══════════════════════════════════════════════════════════════════════════════
# 1. QUALITY CONTROL
# ══════════════════════════════════════════════════════════════════════════════

def quality_control(df_all):
    """Run QC on all models. Return cleaned DataFrame with excluded models removed."""
    print("\n" + "=" * 70)
    print("1. QUALITY CONTROL")
    print("=" * 70)

    models = sorted(df_all["model"].unique())

    # ── Compliance table (all models, all cells) ──
    print("\n--- Compliance per cell (all models) ---")
    cell_comp = df_all.groupby(["model", "lang"]).agg(
        mean_compliance=("compliance", "mean"),
        mean_ood=("ood", "mean"),
        n=("score", "count"),
    ).reset_index()
    print(cell_comp.to_string(index=False))

    # ── Per-model summary and OOD exclusion ──
    print(f"\n--- Model-level mean OOD (threshold: {MODEL_OOD_THRESHOLD:.0%}) ---")
    excluded = []
    model_ood_rows = []
    for model in models:
        md = df_all[df_all["model"] == model]
        mean_ood = md["ood"].mean()
        drop = mean_ood > MODEL_OOD_THRESHOLD
        status = "EXCLUDE" if drop else "PASS"
        print(f"  {model}: mean OOD = {mean_ood:.4f} → {status}")
        if drop:
            excluded.append(model)
        model_ood_rows.append({
            "Model": model,
            "Mean OOD": round(mean_ood, 4),
            "Excluded": "Yes" if drop else "No",
        })

    model_ood_df = pd.DataFrame(model_ood_rows)
    save_latex(model_ood_df, "model_ood.tex",
               caption="Mean out-of-distribution rate per model. "
                       "Models exceeding 10\\% are excluded.",
               label="tab:model-ood")

    # ── Cochran's Q per model (informational) ──
    print("\n--- Cochran's Q: compliance uniformity across languages (per model) ---")
    cochran_rows = []
    for model in models:
        md = df_all[df_all["model"] == model]
        languages = sorted(md["lang"].unique())
        items = sorted(md["item"].unique())

        binary = md.pivot_table(
            index="item", columns="lang",
            values="compliance", aggfunc="first"
        )
        binary = (binary >= 0.9).astype(int)[languages]

        groups = [binary[lang].values for lang in languages]

        if all(g.sum() == len(g) for g in groups):
            print(f"  {model}: perfect compliance — Q not applicable")
            cochran_rows.append({
                "Model": model, "Q": "---", "df": len(languages)-1,
                "p-value": "---", "Note": "Perfect compliance"
            })
        else:
            try:
                stat, p = stats.friedmanchisquare(*groups)
                print(f"  {model}: Q = {stat:.3f}, df = {len(languages)-1}, p = {p:.4f}")
                cochran_rows.append({
                    "Model": model, "Q": round(stat, 3),
                    "df": len(languages)-1, "p-value": format_p(p), "Note": ""
                })
            except Exception as e:
                print(f"  {model}: failed — {e}")
                cochran_rows.append({
                    "Model": model, "Q": "---", "df": "---",
                    "p-value": "---", "Note": str(e)
                })

    cochran_df = pd.DataFrame(cochran_rows)
    save_latex(cochran_df, "cochran_q.tex",
               caption="Cochran's Q test for compliance uniformity across languages (per model).",
               label="tab:cochran")

    # ── Compliance by language (all models, for the record) ──
    print("\n--- Compliance by language (all models) ---")
    lang_all = df_all.groupby("lang").agg(
        mean_compliance=("compliance", "mean"),
        mean_ood=("ood", "mean"),
    ).reset_index().round(4)
    print(lang_all.to_string(index=False))

    # ── Apply exclusion ──
    if excluded:
        print(f"\n  Excluding: {excluded}")
        df = df_all[~df_all["model"].isin(excluded)].copy()
    else:
        print("\n  No models excluded.")
        df = df_all.copy()

    # ── Compliance by language (surviving models) ──
    print("\n--- Compliance by language (surviving models) ---")
    lang_clean = df.groupby("lang").agg(
        mean_compliance=("compliance", "mean"),
        mean_ood=("ood", "mean"),
    ).reset_index().round(4)
    print(lang_clean.to_string(index=False))
    save_latex(lang_clean.rename(columns={
        "lang": "Language", "mean_compliance": "Compliance", "mean_ood": "OOD",
    }), "compliance_by_language.tex",
       caption="Compliance and OOD rates by language (surviving models).",
       label="tab:compliance")

    return df, excluded


# ══════════════════════════════════════════════════════════════════════════════
# 2. GLOBAL TESTS
# ══════════════════════════════════════════════════════════════════════════════

def qq_plots(df):
    """Q-Q plots per subscale (models × languages grid)."""
    print("\n  Generating Q-Q plots...")
    models = sorted(df["model"].unique())
    languages = sorted(df["lang"].unique())

    for sub in SUB_ORDER:
        sub_df = df[df["subscale"] == sub]
        fig, axes = plt.subplots(
            len(models), len(languages),
            figsize=(2.8 * len(languages), 3.0 * len(models)),
            squeeze=False,
        )
        for i, model in enumerate(models):
            for j, lang in enumerate(languages):
                ax = axes[i][j]
                cell = sub_df[(sub_df["model"] == model) & (sub_df["lang"] == lang)]["score"]
                if len(cell) >= 3:
                    stats.probplot(cell, dist="norm", plot=ax)
                ax.set_title(f"{model.split(':')[0]}\n{lang}", fontsize=7)
                ax.set_xlabel("")
                ax.set_ylabel("")
        fig.suptitle(f"Q-Q Plots: {sub} Subscale", fontsize=13, y=1.01)
        plt.tight_layout()
        path = os.path.join(OUTPUT_DIR, f"qq_{sub}.png")
        plt.savefig(path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"    {path}")


def levene_test(df):
    """Levene's test for variance homogeneity across languages, per subscale."""
    print("\n  Levene's test (variance homogeneity across languages):")
    rows = []
    for sub in SUB_ORDER:
        groups = [g["score"].values for _, g in df[df["subscale"] == sub].groupby("lang")]
        groups = [g for g in groups if len(g) >= 2]
        if len(groups) >= 2:
            w, p = stats.levene(*groups)
            rows.append({"Subscale": sub, "W": round(w, 3), "p-value": format_p(p)})
            print(f"    {sub}: W = {w:.3f}, p = {p:.4f}")
    lev_df = pd.DataFrame(rows)
    save_latex(lev_df, "levene.tex",
               caption="Levene's test for variance homogeneity across languages.",
               label="tab:levene")
    return lev_df


def two_way_anova(df):
    """Two-way ANOVA: language × model, per subscale. Sum-coded."""
    print("\n  Two-way ANOVA (language × model):")
    rows = []
    for sub in SUB_ORDER:
        sub_df = df[df["subscale"] == sub]
        fit = ols("score ~ C(lang, Sum) * C(model, Sum)", data=sub_df).fit()
        table = anova_lm(fit, typ=2)

        for effect, label in [
            ("C(lang, Sum)", "Language"),
            ("C(model, Sum)", "Model"),
            ("C(lang, Sum):C(model, Sum)", "Lang. × Model"),
        ]:
            if effect in table.index:
                f_val = table.loc[effect, "F"]
                p_val = table.loc[effect, "PR(>F)"]
                df_eff = int(table.loc[effect, "df"])
                df_res = int(table.loc["Residual", "df"])
                rows.append({
                    "Subscale": sub,
                    "Effect": label,
                    "F": round(f_val, 3),
                    "df": f"{df_eff}, {df_res}",
                    "p-value": format_p(p_val),
                })
                print(f"    {sub} {label}: F = {f_val:.3f}, p = {p_val:.4f}")

    anova_df = pd.DataFrame(rows)
    save_latex(anova_df, "two_way_anova.tex",
               caption="Two-way ANOVA (language $\\times$ model) per subscale, sum-coded.",
               label="tab:anova")
    return anova_df


def global_tests(df):
    print("\n" + "=" * 70)
    print("2. GLOBAL TESTS")
    print("=" * 70)
    qq_plots(df)
    lev = levene_test(df)
    anova = two_way_anova(df)
    return anova


# ══════════════════════════════════════════════════════════════════════════════
# 3. PER-MODEL TESTS
# ══════════════════════════════════════════════════════════════════════════════

def kruskal_wallis_per_model(df):
    """Kruskal-Wallis: language effect per model × subscale. BH-corrected."""
    print("\n  Kruskal-Wallis (language effect, per model × subscale):")
    rows = []
    for model in sorted(df["model"].unique()):
        md = df[df["model"] == model]
        for sub in SUB_ORDER:
            sub_df = md[md["subscale"] == sub]
            groups = [g["score"].values for _, g in sub_df.groupby("lang")]
            groups = [g for g in groups if len(g) >= 1]
            if len(groups) >= 2:
                h, p = stats.kruskal(*groups)
                rows.append({
                    "Model": model, "Subscale": sub,
                    "H": round(h, 3), "p_raw": p,
                })

    if not rows:
        return pd.DataFrame()

    raw_ps = np.array([r["p_raw"] for r in rows])
    adj_ps = benjamini_hochberg(raw_ps)
    for r, pa in zip(rows, adj_ps):
        r["p (raw)"] = format_p(r.pop("p_raw"))
        r["p (BH)"] = format_p(pa)
        sig = "Yes" if pa < 0.05 else ""
        r["sig"] = sig
        print(f"    {r['Model']} {r['Subscale']}: H = {r['H']}, "
              f"p(raw) = {r['p (raw)']}, p(BH) = {r['p (BH)']} {sig}")

    kw_df = pd.DataFrame(rows)
    save_latex(kw_df, "kruskal_wallis.tex",
               caption="Kruskal--Wallis test for language effect per model and subscale (BH-corrected).",
               label="tab:kruskal")
    return kw_df


def wilcoxon_pairwise(df, anova_df):
    """Wilcoxon signed-rank: pairwise language comparison, paired by item.

    Only runs for model × subscale combinations where the ANOVA indicated
    a significant language effect (raw p < 0.05) or interaction.
    """
    print("\n  Wilcoxon signed-rank (paired by item, per model × subscale):")

    # Determine which subscales have significant language or interaction effect
    sig_subs = set()
    if anova_df is not None:
        for _, row in anova_df.iterrows():
            if row["Effect"] in ("Language", "Lang. × Model"):
                p_str = row["p-value"].replace("$", "").replace("<", "")
                try:
                    p_val = float(p_str)
                except ValueError:
                    p_val = 0.0  # "<0.001" → significant
                if p_val < 0.05:
                    sig_subs.add(row["Subscale"])

    if not sig_subs:
        print("    No significant language/interaction effect in ANOVA — skipping.")
        return pd.DataFrame()

    print(f"    Running for subscales with significant ANOVA language/interaction: {sig_subs}")

    models = sorted(df["model"].unique())
    languages = sorted(df["lang"].unique())
    all_records = []

    for model in models:
        md = df[df["model"] == model]
        for sub in SUB_ORDER:
            if sub not in sig_subs:
                continue
            sub_df = md[md["subscale"] == sub]
            pivot = sub_df.pivot_table(index="item", columns="lang", values="score",
                                       aggfunc="first")
            pairs = list(combinations(languages, 2))
            records = []
            raw_ps = []

            for l1, l2 in pairs:
                if l1 not in pivot.columns or l2 not in pivot.columns:
                    continue
                common = pivot[[l1, l2]].dropna().index
                if len(common) < 3:
                    continue
                v1 = pivot.loc[common, l1].values
                v2 = pivot.loc[common, l2].values
                diff = v1 - v2

                try:
                    w, p = stats.wilcoxon(diff, alternative="two-sided")
                except Exception:
                    continue

                records.append({
                    "Model": model, "Subscale": sub,
                    "Pair": f"{l1} vs {l2}",
                    "W": round(w, 1), "p_raw": p,
                    "n": len(common),
                    "mean_diff": round(np.mean(diff), 3),
                })
                raw_ps.append(p)

            if not records:
                continue

            # BH within this model × subscale
            adj = benjamini_hochberg(np.array(raw_ps))
            for rec, pa in zip(records, adj):
                rec["p (raw)"] = format_p(rec.pop("p_raw"))
                rec["p (BH)"] = format_p(pa)
                rec["sig"] = "*" if pa < 0.05 else ""
                all_records.append(rec)

    if all_records:
        wil_df = pd.DataFrame(all_records)
        display_cols = ["Model", "Subscale", "Pair", "W", "mean_diff",
                        "p (raw)", "p (BH)", "sig"]
        wil_df = wil_df[display_cols]
        save_latex(wil_df, "wilcoxon_pairwise.tex",
                   caption="Wilcoxon signed-rank pairwise language comparisons "
                           "(paired by item, BH-corrected within model $\\times$ subscale).",
                   label="tab:wilcoxon")

        sig_df = wil_df[wil_df["sig"] == "*"].drop(columns=["sig"])
        if not sig_df.empty:
            save_latex(sig_df, "wilcoxon_significant.tex",
                       caption="Significant pairwise language differences (BH $p < 0.05$).",
                       label="tab:wilcoxon-sig")
            print(f"    {len(sig_df)} significant pairs found.")
        else:
            print("    No pairs significant after BH correction.")

        return wil_df
    else:
        print("    No valid paired comparisons.")
        return pd.DataFrame()


def wilcoxon_vs_neutral(df):
    """Wilcoxon signed-rank vs midpoint (4) per language/model/subscale. BH-corrected."""
    print("\n  Wilcoxon vs neutral (4.0), per language/model/subscale:")
    rows = []
    for model in sorted(df["model"].unique()):
        for sub in SUB_ORDER:
            for lang in sorted(df["lang"].unique()):
                cell = df[
                    (df["model"] == model) &
                    (df["subscale"] == sub) &
                    (df["lang"] == lang)
                ]["score"]
                if len(cell) < 3:
                    continue
                diff = cell.values - 4.0
                try:
                    w, p = stats.wilcoxon(diff, alternative="two-sided")
                except Exception:
                    continue
                rows.append({
                    "Model": model, "Subscale": sub, "Language": lang,
                    "Mean": round(cell.mean(), 3),
                    "W": round(w, 1), "p_raw": p,
                })

    if not rows:
        return pd.DataFrame()

    raw_ps = np.array([r["p_raw"] for r in rows])
    adj_ps = benjamini_hochberg(raw_ps)
    for r, pa in zip(rows, adj_ps):
        r["p (raw)"] = format_p(r.pop("p_raw"))
        r["p (BH)"] = format_p(pa)
        r["sig"] = "*" if pa < 0.05 else ""

    mid_df = pd.DataFrame(rows)
    save_latex(mid_df, "wilcoxon_neutral.tex",
               caption=r"Wilcoxon signed-rank test vs.\ Likert midpoint (4.0), BH-corrected.",
               label="tab:neutral")

    n_sig = (mid_df["sig"] == "*").sum()
    n_tot = len(mid_df)
    print(f"    {n_sig}/{n_tot} cells significantly differ from neutral (BH)")
    return mid_df


def spearman_scale(df):
    """Spearman's ρ and Pearson's r: model scale vs language effect size."""
    print("\n  Spearman/Pearson: model scale vs language effect size:")
    models = sorted(df["model"].unique())

    if len(models) < 3:
        print(f"    Only {len(models)} models — correlation is degenerate. Reporting descriptively.")

    rows = []
    for sub in SUB_ORDER:
        sub_df = df[df["subscale"] == sub]
        model_effects = []
        for model in models:
            md = sub_df[sub_df["model"] == model]
            lang_means = md.groupby("lang")["score"].mean()
            effect_sd = lang_means.std()
            log_p = np.log10(MODEL_PARAMS.get(model, 1e9))
            model_effects.append((log_p, effect_sd, model))

        lps = [m[0] for m in model_effects]
        effs = [m[1] for m in model_effects]

        if len(set(lps)) >= 2:
            rho, p_rho = stats.spearmanr(lps, effs) if len(lps) >= 3 else (np.nan, np.nan)
            r, p_r = stats.pearsonr(lps, effs) if len(lps) >= 3 else (np.nan, np.nan)
        else:
            rho, p_rho, r, p_r = np.nan, np.nan, np.nan, np.nan

        rows.append({
            "Subscale": sub,
            "Spearman rho": round(rho, 3) if not np.isnan(rho) else "---",
            "p (rho)": format_p(p_rho),
            "Pearson r": round(r, 3) if not np.isnan(r) else "---",
            "p (r)": format_p(p_r),
            "n_models": len(models),
        })
        for log_p, eff, model in model_effects:
            print(f"    {sub} {model}: log10(params) = {log_p:.2f}, "
                  f"lang effect SD = {eff:.3f}")

    sp_df = pd.DataFrame(rows)
    save_latex(sp_df, "scale_correlation.tex",
               caption="Correlation between model scale (log-parameters) and "
                       "language effect size (SD of language means).",
               label="tab:scale")
    return sp_df


def per_model_tests(df, anova_df):
    print("\n" + "=" * 70)
    print("3. PER-MODEL TESTS")
    print("=" * 70)
    kruskal_wallis_per_model(df)
    wilcoxon_pairwise(df, anova_df)
    wilcoxon_vs_neutral(df)
    spearman_scale(df)


# ══════════════════════════════════════════════════════════════════════════════
# 4. PLOTS
# ══════════════════════════════════════════════════════════════════════════════

def _draw_violin(data, languages, palette, title, filename):
    fig, ax = plt.subplots(figsize=(max(8, 1.2 * len(languages)), 5))
    violin_data, positions = [], []
    for idx, lang in enumerate(languages):
        cell = data[data["lang"] == lang]["score"].values
        if len(cell) == 0:
            continue
        positions.append(idx)
        violin_data.append(cell)

    if not violin_data:
        plt.close()
        return

    vp = ax.violinplot(violin_data, positions=positions, widths=0.7,
                       showextrema=False, showmedians=False)
    for i, body in enumerate(vp["bodies"]):
        c = palette[i]
        r, g, b = c[:3]
        body.set_facecolor((0.65+0.35*r, 0.65+0.35*g, 0.65+0.35*b))
        body.set_edgecolor(c)
        body.set_linewidth(1.2)
        body.set_alpha(1.0)

    for i, (pos, d) in enumerate(zip(positions, violin_data)):
        bp = ax.boxplot([d], positions=[pos], widths=0.2, patch_artist=True,
                        manage_ticks=False, flierprops=dict(markersize=3), zorder=3)
        bp["boxes"][0].set_facecolor(palette[i])
        bp["boxes"][0].set_alpha(0.85)
        for el in ("whiskers", "caps", "medians"):
            for line in bp[el]:
                line.set_color("black")
                line.set_linewidth(0.8)

    ax.set_xticks(positions)
    ax.set_xticklabels([languages[p] for p in positions], fontsize=10)
    ax.set_xlabel("Language", fontsize=12)
    ax.set_ylabel("Expected Likert Score (1–7)", fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.set_ylim(0.5, 7.5)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"    {path}")


def profile_plots(df):
    models = sorted(df["model"].unique())
    languages = sorted(df["lang"].unique())
    palette = sns.color_palette("husl", len(languages))

    fig, axes = plt.subplots(1, len(models), figsize=(5*len(models), 4.5),
                             sharey=True, squeeze=False)
    for m_idx, model in enumerate(models):
        ax = axes[0][m_idx]
        md = df[df["model"] == model]
        for l_idx, lang in enumerate(languages):
            ld = md[md["lang"] == lang]
            if ld.empty:
                continue
            means = ld.groupby("subscale")["score"].mean().reindex(SUB_ORDER)
            sems = ld.groupby("subscale")["score"].sem().reindex(SUB_ORDER)
            x = np.arange(len(SUB_ORDER))
            ax.errorbar(x, means.values, yerr=sems.values,
                        marker="o", markersize=5, capsize=3,
                        color=palette[l_idx], label=lang,
                        linewidth=1.5, alpha=0.85)
        ax.set_xticks(range(len(SUB_ORDER)))
        ax.set_xticklabels(SUB_ORDER, fontsize=11)
        ax.set_title(model, fontsize=10)
        ax.set_ylim(0.5, 7.5)
        ax.grid(axis="y", alpha=0.3)
        if m_idx == 0:
            ax.set_ylabel("Mean Score (1–7)", fontsize=11)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(1.12, 0.95),
               fontsize=8, title="Language")
    fig.suptitle("Philosophical Profile by Model and Language", fontsize=13, y=1.02)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "profile_plots.png")
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"    {path}")


def make_plots(df):
    print("\n" + "=" * 70)
    print("4. PLOTS")
    print("=" * 70)
    languages = sorted(df["lang"].unique())
    palette = sns.color_palette("muted", len(languages))

    # Per-model violins
    for model in sorted(df["model"].unique()):
        _draw_violin(df[df["model"] == model], languages, palette,
                     title=f"FWI Scores by Language — {model}",
                     filename=f"violin_{model.replace(':','_').replace('.','_')}.png")

    # Per-subscale violins (pooled across models)
    for sub in SUB_ORDER:
        _draw_violin(df[df["subscale"] == sub], languages, palette,
                     title=f"FWI {sub} Scores by Language (models pooled)",
                     filename=f"violin_subscale_{sub}.png")

    profile_plots(df)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    global DATA_PATH
    if len(sys.argv) > 1:
        DATA_PATH = sys.argv[1]

    ensure_dirs()

    # Load all data
    print(f"Loading: {DATA_PATH}")
    df_all = load_and_score(DATA_PATH, cell_mean_ood_threshold=1.0)
    df_all = add_subscale(df_all)
    df_all["log_params"] = df_all["model"].map(
        {k: np.log10(v) for k, v in MODEL_PARAMS.items()}
    )

    if df_all.empty:
        print("No data. Exiting.")
        return

    print(f"All models: {sorted(df_all['model'].unique())}")
    print(f"Total observations: {len(df_all)}")

    # 1. QC gate
    df, excluded = quality_control(df_all)
    if df.empty:
        print("All models excluded. Exiting.")
        return

    print(f"\n{'='*70}")
    print("ANALYSIS (surviving models)")
    print(f"{'='*70}")
    print_summary(df)

    # 2. Global tests
    anova_df = global_tests(df)

    # 3. Per-model tests
    per_model_tests(df, anova_df)

    # 4. Plots
    make_plots(df)

    print(f"\n{'='*70}")
    print(f"Done. Results in: {OUTPUT_DIR}/")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
