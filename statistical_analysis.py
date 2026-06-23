"""
Statistical analysis pipeline for the FWI project.

Research question: Do multilingual LLMs express different philosophical
stances depending on prompt language?

Pipeline:
1. QC — Cell-level OOD exclusion (>10%); Cochran's Q per model
   (language uniformity of compliance).
2. Assumption checks — Q-Q plots, Levene's test.
3. Kruskal-Wallis — Language effect per model × subscale.
4. Cross-language Spearman — Item-level correlation between language
   pairs, averaged to subscale level.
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
from itertools import combinations

from analyze_fwi import load_and_score

# ── Constants ────────────────────────────────────────────────────────────────

SUBSCALES = {"FW": [0,1,2,3,4], "DE": [5,6,7,8,9], "DU": [10,11,12,13,14]}
SUB_ORDER = ["FW", "DE", "DU"]

CELL_OOD_THRESHOLD = 0.10  # exclude language-model cells with mean OOD > 10%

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


# ══════════════════════════════════════════════════════════════════════════════
# 1. QUALITY CONTROL
# ══════════════════════════════════════════════════════════════════════════════

def quality_control(df_all):
    """Cell-level OOD exclusion and Cochran's Q per model."""
    print("\n" + "=" * 70)
    print("1. QUALITY CONTROL")
    print("=" * 70)

    models = sorted(df_all["model"].unique())

    # ── Cell-level OOD ──
    cell_ood = df_all.groupby(["model", "lang"]).agg(
        mean_compliance=("compliance", "mean"),
        mean_ood=("ood", "mean"),
        n=("score", "count"),
    ).reset_index()

    print(f"\n--- Cell-level OOD (threshold: {CELL_OOD_THRESHOLD:.0%}) ---")
    excluded_cells = []
    for _, row in cell_ood.iterrows():
        status = "EXCLUDE" if row["mean_ood"] > CELL_OOD_THRESHOLD else "pass"
        if status == "EXCLUDE":
            excluded_cells.append((row["model"], row["lang"]))
            print(f"  {row['model']} × {row['lang']}: "
                  f"OOD = {row['mean_ood']:.4f} → EXCLUDE")

    if not excluded_cells:
        print("  No cells excluded.")

    # Save cell OOD table
    cell_ood_display = cell_ood.copy()
    cell_ood_display["Excluded"] = cell_ood_display.apply(
        lambda r: "Yes" if (r["model"], r["lang"]) in excluded_cells else "", axis=1
    )
    save_latex(
        cell_ood_display.rename(columns={
            "model": "Model", "lang": "Language",
            "mean_ood": "Mean OOD", "mean_compliance": "Compliance",
        })[["Model", "Language", "Compliance", "Mean OOD", "Excluded"]].round(4),
        "cell_ood.tex",
        caption="Cell-level compliance and OOD rates. "
                "Cells exceeding 10\\% mean OOD are excluded.",
        label="tab:cell-ood",
    )

    # ── Cochran's Q per model (informational) ──
    print("\n--- Cochran's Q: compliance uniformity across languages (per model) ---")
    cochran_rows = []
    for model in models:
        md = df_all[df_all["model"] == model]
        languages = sorted(md["lang"].unique())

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
               caption="Cochran's Q test for compliance uniformity across "
                       "languages (per model, computed before cell exclusion).",
               label="tab:cochran")

    # ── Apply cell exclusion ──
    df = df_all.copy()
    for model, lang in excluded_cells:
        df = df[~((df["model"] == model) & (df["lang"] == lang))]

    print(f"\n  Excluded {len(excluded_cells)} cells.")
    print(f"  Remaining: {len(df)} observations")

    # ── Summary per model after exclusion ──
    print("\n--- Surviving design ---")
    for model in sorted(df["model"].unique()):
        langs = sorted(df[df["model"] == model]["lang"].unique())
        print(f"  {model}: {len(langs)} languages — {', '.join(langs)}")

    # ── Compliance by language (surviving cells) ──
    lang_clean = df.groupby("lang").agg(
        mean_compliance=("compliance", "mean"),
        mean_ood=("ood", "mean"),
    ).reset_index().round(4)
    save_latex(lang_clean.rename(columns={
        "lang": "Language", "mean_compliance": "Compliance", "mean_ood": "OOD",
    }), "compliance_by_language.tex",
       caption="Compliance and OOD rates by language (surviving cells).",
       label="tab:compliance")

    return df, excluded_cells


# ══════════════════════════════════════════════════════════════════════════════
# 2. ASSUMPTION CHECKS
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


def assumption_checks(df):
    print("\n" + "=" * 70)
    print("2. ASSUMPTION CHECKS")
    print("=" * 70)
    qq_plots(df)
    levene_test(df)


# ══════════════════════════════════════════════════════════════════════════════
# 3. KRUSKAL-WALLIS
# ══════════════════════════════════════════════════════════════════════════════

def kruskal_wallis(df):
    """Kruskal-Wallis: language effect per model × subscale. BH-corrected."""
    print("\n" + "=" * 70)
    print("3. KRUSKAL-WALLIS (language effect per model)")
    print("=" * 70)

    rows = []
    for model in sorted(df["model"].unique()):
        md = df[df["model"] == model]
        langs = sorted(md["lang"].unique())
        for sub in SUB_ORDER:
            sub_df = md[md["subscale"] == sub]
            groups = [g["score"].values for _, g in sub_df.groupby("lang")]
            groups = [g for g in groups if len(g) >= 1]
            if len(groups) >= 2:
                h, p = stats.kruskal(*groups)
                rows.append({
                    "Model": model, "Subscale": sub,
                    "n_langs": len(langs),
                    "H": round(h, 3), "p_raw": p,
                })

    if not rows:
        print("  No valid tests.")
        return pd.DataFrame()

    raw_ps = np.array([r["p_raw"] for r in rows])
    adj_ps = benjamini_hochberg(raw_ps)
    for r, pa in zip(rows, adj_ps):
        r["p (raw)"] = format_p(r.pop("p_raw"))
        r["p (BH)"] = format_p(pa)
        r["sig"] = "*" if pa < 0.05 else ""
        print(f"  {r['Model']} {r['Subscale']} ({r['n_langs']} langs): "
              f"H = {r['H']}, p(raw) = {r['p (raw)']}, p(BH) = {r['p (BH)']} {r['sig']}")

    kw_df = pd.DataFrame(rows)
    save_latex(kw_df, "kruskal_wallis.tex",
               caption="Kruskal--Wallis test for language effect per model "
                       "and subscale (BH-corrected).",
               label="tab:kruskal")
    return kw_df


# ══════════════════════════════════════════════════════════════════════════════
# 4. CROSS-LANGUAGE SPEARMAN
# ══════════════════════════════════════════════════════════════════════════════

def cross_language_spearman(df):
    """Spearman correlation of item-level scores between language pairs.

    For each language pair and subscale, scores are aligned by (item, model).
    High rho means the two languages rank the same item-model combinations
    similarly — i.e. shared response patterns across items.
    """
    print("\n" + "=" * 70)
    print("4. CROSS-LANGUAGE SPEARMAN")
    print("=" * 70)

    languages = sorted(df["lang"].unique())
    lang_pairs = list(combinations(languages, 2))

    all_rows = []
    for sub in SUB_ORDER:
        sub_df = df[df["subscale"] == sub]
        print(f"\n  --- {sub} ---")

        for l1, l2 in lang_pairs:
            d1 = sub_df[sub_df["lang"] == l1].set_index(["item", "model"])["score"]
            d2 = sub_df[sub_df["lang"] == l2].set_index(["item", "model"])["score"]
            common = d1.index.intersection(d2.index)
            if len(common) < 5:
                continue
            rho, p = stats.spearmanr(d1.loc[common], d2.loc[common])
            all_rows.append({
                "Subscale": sub,
                "Lang 1": l1, "Lang 2": l2,
                "n": len(common),
                "rho": round(rho, 3),
                "p_raw": p,
            })

    if not all_rows:
        print("  No valid pairs.")
        return pd.DataFrame()

    # BH across all tests
    raw_ps = np.array([r["p_raw"] for r in all_rows])
    adj_ps = benjamini_hochberg(raw_ps)
    for r, pa in zip(all_rows, adj_ps):
        r["p (raw)"] = format_p(r.pop("p_raw"))
        r["p (BH)"] = format_p(pa)
        r["sig"] = "*" if pa < 0.05 else ""

    sp_df = pd.DataFrame(all_rows)
    save_latex(sp_df[["Subscale", "Lang 1", "Lang 2", "n", "rho",
                       "p (raw)", "p (BH)", "sig"]],
               "cross_language_spearman.tex",
               caption="Spearman correlation of item-level scores between "
                       "language pairs (BH-corrected).",
               label="tab:lang-spearman")

    # Summary: mean rho per subscale
    print("\n  Mean rho per subscale:")
    for sub in SUB_ORDER:
        sub_rows = [r for r in all_rows if r["Subscale"] == sub]
        rhos = [r["rho"] for r in sub_rows]
        n_sig = sum(1 for r in sub_rows if r["sig"] == "*")
        print(f"    {sub}: mean rho = {np.mean(rhos):.3f}, "
              f"{n_sig}/{len(sub_rows)} pairs significant (BH)")

    # Summary: mean rho per language
    print("\n  Mean rho per language (across all subscales):")
    for lang in languages:
        lang_rows = [r for r in all_rows
                     if r["Lang 1"] == lang or r["Lang 2"] == lang]
        rhos = [r["rho"] for r in lang_rows]
        print(f"    {lang:<12}: mean rho = {np.mean(rhos):+.3f}")

    return sp_df


# ══════════════════════════════════════════════════════════════════════════════
# 5. PLOTS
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
    ax.set_ylabel("Expected Likert Score (1-7)", fontsize=12)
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
            ax.set_ylabel("Mean Score (1-7)", fontsize=11)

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
    print("5. PLOTS")
    print("=" * 70)
    languages = sorted(df["lang"].unique())
    palette = sns.color_palette("muted", len(languages))

    # Per-model violins
    for model in sorted(df["model"].unique()):
        md = df[df["model"] == model]
        model_langs = sorted(md["lang"].unique())
        _draw_violin(md, model_langs, palette[:len(model_langs)],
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

    # Load all data (no cell exclusion yet)
    print(f"Loading: {DATA_PATH}")
    df_all = load_and_score(DATA_PATH, cell_mean_ood_threshold=1.0)
    df_all = add_subscale(df_all)

    if df_all.empty:
        print("No data. Exiting.")
        return

    print(f"All models: {sorted(df_all['model'].unique())}")
    print(f"Total observations: {len(df_all)}")

    # 1. QC — cell-level exclusion + Cochran's Q
    df, excluded = quality_control(df_all)
    if df.empty:
        print("All data excluded. Exiting.")
        return

    # 2. Assumption checks
    assumption_checks(df)

    # 3. Kruskal-Wallis
    kruskal_wallis(df)

    # 4. Cross-language Spearman
    cross_language_spearman(df)

    # 5. Plots
    make_plots(df)

    print(f"\n{'='*70}")
    print(f"Done. Results in: {OUTPUT_DIR}/")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
