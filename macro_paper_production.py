#!/usr/bin/env python3
"""
macro_paper_production.py

Publication-quality figures and raw data tables for the macro-stage analysis
(all male vs all female serial killer media coverage, adjectives only).

Normalization: per 10,000 total corpus words — identical to micro stage.
Visual style:  matches micro_stage_figures.py exactly.

Run:
    python3 macro_paper_production.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR   = Path("/Users/josejuan/Desktop/Igas Code/framing_analysis_outputs_framing_focused")
FIG_DIR    = Path("/Users/josejuan/Desktop/Igas Code/macro_paper_figures")
TABLE_DIR  = Path("/Users/josejuan/Desktop/Igas Code/macro_paper_tables")
FIG_DIR.mkdir(exist_ok=True)
TABLE_DIR.mkdir(exist_ok=True)

# ── Style — mirrors micro_stage_figures.py ────────────────────────────────────
mpl.rcParams.update({
    "font.family":       "serif",
    "font.serif":        ["Georgia", "Times New Roman", "DejaVu Serif"],
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.linewidth":    0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "axes.labelsize":    11,
    "xtick.labelsize":   9.5,
    "ytick.labelsize":   9.5,
    "legend.fontsize":   9.5,
    "figure.dpi":        180,
})

C_MALE   = "#2E5E8E"   # blue  (Shipman colour in micro)
C_FEMALE = "#C0392B"   # red   (Allitt colour in micro)
DPI      = 300

# ── Load raw data ─────────────────────────────────────────────────────────────
_top_raw    = pd.read_csv(DATA_DIR / "top_words_by_corpus.csv")
_log_raw    = pd.read_csv(DATA_DIR / "distinctive_words_log_odds.csv")
_summ_raw   = pd.read_csv(DATA_DIR / "corpus_summary.csv")
_sim_raw    = pd.read_csv(DATA_DIR / "corpus_similarity_metrics.csv")

# ── Per-10k-corpus-words normalization (matches micro) ────────────────────────
# The pipeline normalises by adjective tokens; here we re-normalise by total
# corpus words so every rate is directly comparable to the micro-stage tables.
_summ_idx   = _summ_raw.set_index("corpus")
MALE_WORDS   = int(_summ_idx.loc["male",   "total_tokens_in_docs"])
FEMALE_WORDS = int(_summ_idx.loc["female", "total_tokens_in_docs"])

def per10k(count: float, total_words: int) -> float:
    return round(count / total_words * 10_000, 2) if total_words else 0.0

# Rebuild log-odds table with corpus-word normalisation
log_df = _log_raw.copy()
log_df["male_per_10k_words"]   = log_df["male_count"].apply(lambda c: per10k(c, MALE_WORDS))
log_df["female_per_10k_words"] = log_df["female_count"].apply(lambda c: per10k(c, FEMALE_WORDS))

# Rebuild top-words table with corpus-word normalisation
top_df = _top_raw.copy()
top_df["per_10k_words"] = top_df.apply(
    lambda r: per10k(r["count"], MALE_WORDS if r["corpus"] == "male" else FEMALE_WORDS), axis=1
)


# ─────────────────────────────────────────────────────────────────────────────
# Tables
# ─────────────────────────────────────────────────────────────────────────────

def make_tables() -> None:
    summ = _summ_raw.copy()
    summ["adj_per_100_words"] = (
        summ["adjective_tokens"] / summ["total_tokens_in_docs"] * 100
    ).round(2)

    # Table 1 — Corpus statistics
    t1 = summ[[
        "corpus", "documents", "total_pages", "total_tokens_in_docs",
        "adjective_tokens", "adjective_vocabulary_size",
        "adj_per_100_words", "lexical_diversity_ttr", "hapax_ratio",
    ]].rename(columns={
        "total_tokens_in_docs":      "total_words",
        "adjective_tokens":          "total_adjectives",
        "adjective_vocabulary_size": "adjective_vocab_size",
        "adj_per_100_words":         "adjectives_per_100_words",
    })
    t1.to_csv(TABLE_DIR / "table_1_corpus_statistics.csv", index=False)
    print("  table_1_corpus_statistics.csv")

    # Table 2 — All adjective frequencies (shared + exclusive), per-10k-words
    t2 = log_df[[
        "token", "male_count", "female_count",
        "male_per_10k_words", "female_per_10k_words",
        "z_score", "favours",
    ]].copy()
    t2 = t2.sort_values(["male_count", "female_count"], ascending=False)
    t2.columns = [
        "adjective", "male_count", "female_count",
        "male_per_10k_words", "female_per_10k_words",
        "z_score", "favours",
    ]
    t2.to_csv(TABLE_DIR / "table_2_all_adjective_frequencies.csv", index=False)
    print("  table_2_all_adjective_frequencies.csv")

    # Table 3 — Top adjectives, female corpus
    t3 = top_df[top_df["corpus"] == "female"][[
        "rank", "word", "count", "per_10k_words"
    ]].rename(columns={"word": "adjective", "per_10k_words": "per_10k_corpus_words"})
    t3.to_csv(TABLE_DIR / "table_3_top_adjectives_female.csv", index=False)
    print("  table_3_top_adjectives_female.csv")

    # Table 4 — Top adjectives, male corpus
    t4 = top_df[top_df["corpus"] == "male"][[
        "rank", "word", "count", "per_10k_words"
    ]].rename(columns={"word": "adjective", "per_10k_words": "per_10k_corpus_words"})
    t4.to_csv(TABLE_DIR / "table_4_top_adjectives_male.csv", index=False)
    print("  table_4_top_adjectives_male.csv")

    # Table 5 — Most distinctive adjectives, male-coded (top 20)
    t5 = log_df.head(20)[[
        "token", "z_score", "male_count", "female_count",
        "male_per_10k_words", "female_per_10k_words", "favours",
    ]].copy()
    t5.columns = [
        "adjective", "z_score", "male_count", "female_count",
        "male_per_10k_words", "female_per_10k_words", "favours",
    ]
    t5.to_csv(TABLE_DIR / "table_5_distinctive_adjectives_male.csv", index=False)
    print("  table_5_distinctive_adjectives_male.csv")

    # Table 6 — Most distinctive adjectives, female-coded (top 20)
    t6 = log_df.tail(20).sort_values("z_score")[[
        "token", "z_score", "male_count", "female_count",
        "male_per_10k_words", "female_per_10k_words", "favours",
    ]].copy()
    t6.columns = [
        "adjective", "z_score", "male_count", "female_count",
        "male_per_10k_words", "female_per_10k_words", "favours",
    ]
    t6.to_csv(TABLE_DIR / "table_6_distinctive_adjectives_female.csv", index=False)
    print("  table_6_distinctive_adjectives_female.csv")

    # Table 7 — Shared adjectives (appear in both corpora), top 30 by combined freq
    shared = log_df[(log_df["male_count"] > 0) & (log_df["female_count"] > 0)].copy()
    shared["combined_per_10k"] = shared["male_per_10k_words"] + shared["female_per_10k_words"]
    t7 = (
        shared.sort_values("combined_per_10k", ascending=False)
        .head(30)[[
            "token", "male_count", "female_count",
            "male_per_10k_words", "female_per_10k_words",
            "z_score", "favours",
        ]]
        .reset_index(drop=True)
    )
    t7.columns = [
        "adjective", "male_count", "female_count",
        "male_per_10k_words", "female_per_10k_words",
        "z_score", "favours",
    ]
    t7.to_csv(TABLE_DIR / "table_7_shared_adjectives.csv", index=False)
    print("  table_7_shared_adjectives.csv")

    # Table 8 — Corpus similarity metrics
    _sim_raw.to_csv(TABLE_DIR / "table_8_corpus_similarity.csv", index=False)
    print("  table_8_corpus_similarity.csv")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 1 — Corpus overview  (grouped bars + stats table)
# ─────────────────────────────────────────────────────────────────────────────
def fig_corpus_overview() -> Path:
    si = _summ_raw.set_index("corpus")

    metrics = {
        "Documents":         [int(si.loc["male",   "documents"]),          int(si.loc["female", "documents"])],
        "Pages":             [int(si.loc["male",   "total_pages"]),         int(si.loc["female", "total_pages"])],
        "Total words":       [MALE_WORDS,                                   FEMALE_WORDS],
        "Adjective tokens":  [int(si.loc["male",   "adjective_tokens"]),    int(si.loc["female", "adjective_tokens"])],
        "Adj. vocab size":   [int(si.loc["male",   "adjective_vocabulary_size"]),
                              int(si.loc["female", "adjective_vocabulary_size"])],
    }

    x      = np.arange(len(metrics))
    width  = 0.35
    labels = list(metrics.keys())
    male_v = [v[0] for v in metrics.values()]
    fem_v  = [v[1] for v in metrics.values()]

    fig = plt.figure(figsize=(13, 4.5), constrained_layout=True)
    gs  = GridSpec(1, 2, figure=fig, width_ratios=[1.1, 1])
    ax1 = fig.add_subplot(gs[0])

    b1 = ax1.bar(x - width / 2, male_v,  width, color=C_MALE,   label="Male killers",   zorder=3)
    b2 = ax1.bar(x + width / 2, fem_v,   width, color=C_FEMALE, label="Female killers", zorder=3)

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1,
                 f"{h:,}", ha="center", va="bottom", fontsize=7.5, color="#333333")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=28, ha="right")
    ax1.set_ylabel("Count")
    ax1.set_title("A  Sub-corpus and adjective counts", loc="left", fontweight="bold", fontsize=11)
    ax1.legend(frameon=False)
    ax1.set_ylim(0, max(male_v + fem_v) * 1.2)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
    ax1.set_axisbelow(True)

    # Stats table
    ax2 = fig.add_subplot(gs[1])
    ax2.axis("off")

    jsd = float(_sim_raw.loc[_sim_raw["metric"] == "jensen_shannon_divergence", "value"].iloc[0])
    jac = float(_sim_raw.loc[_sim_raw["metric"] == "jaccard_vocab_overlap",      "value"].iloc[0])
    shared_n = int(_sim_raw.loc[_sim_raw["metric"] == "shared_vocabulary_items", "value"].iloc[0])

    m_ttr = round(si.loc["male",   "lexical_diversity_ttr"], 4)
    f_ttr = round(si.loc["female", "lexical_diversity_ttr"], 4)
    m_hap = round(si.loc["male",   "hapax_ratio"], 4)
    f_hap = round(si.loc["female", "hapax_ratio"], 4)
    m_adj_rate = round(int(si.loc["male",   "adjective_tokens"]) / MALE_WORDS   * 100, 2)
    f_adj_rate = round(int(si.loc["female", "adjective_tokens"]) / FEMALE_WORDS * 100, 2)

    table_data = [
        ["Metric",                   "Male killers",          "Female killers"],
        ["Documents",                str(int(si.loc["male",   "documents"])),    str(int(si.loc["female", "documents"]))],
        ["Pages",                    str(int(si.loc["male",   "total_pages"])),  str(int(si.loc["female", "total_pages"]))],
        ["Total words",              f"{MALE_WORDS:,}",       f"{FEMALE_WORDS:,}"],
        ["Adjective tokens",         f"{int(si.loc['male','adjective_tokens']):,}",
                                     f"{int(si.loc['female','adjective_tokens']):,}"],
        ["Adj. per 100 words",       str(m_adj_rate),         str(f_adj_rate)],
        ["Adj. vocab size",          str(int(si.loc["male",   "adjective_vocabulary_size"])),
                                     str(int(si.loc["female", "adjective_vocabulary_size"]))],
        ["Lexical diversity (TTR)",  str(m_ttr),              str(f_ttr)],
        ["Hapax ratio",              str(m_hap),              str(f_hap)],
        ["Shared adj. types",        f"{shared_n}",           "(shared)"],
        ["Jaccard overlap",          f"{jac:.4f}",            "(shared)"],
        ["Jensen-Shannon div.",      f"{jsd:.4f}",            "(shared)"],
    ]

    tbl = ax2.table(
        cellText=table_data[1:], colLabels=table_data[0],
        cellLoc="center", loc="center", bbox=[0, 0, 1, 1],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if row == 0:
            cell.set_facecolor("#2c3e50")
            cell.set_text_props(color="white", fontweight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#f5f5f5")
        else:
            cell.set_facecolor("white")
        if col == 1 and row > 0:
            cell.set_text_props(color=C_MALE, fontweight="bold")
        if col == 2 and row > 0:
            cell.set_text_props(color=C_FEMALE, fontweight="bold")

    ax2.set_title("B  Summary statistics", loc="left", fontweight="bold", fontsize=11, pad=10)

    out = FIG_DIR / "fig1_corpus_overview.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {out.name}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2 — Top adjectives dot plot
# Both corpora on the same axes; sorted by combined frequency.
# ─────────────────────────────────────────────────────────────────────────────
def fig_top_adjectives_dotplot(top_n: int = 25) -> Path:
    shared = log_df[(log_df["male_count"] > 0) & (log_df["female_count"] > 0)].copy()
    shared["combined_per_10k"] = shared["male_per_10k_words"] + shared["female_per_10k_words"]
    top = shared.nlargest(top_n, "combined_per_10k").sort_values("male_per_10k_words")

    fig, ax = plt.subplots(figsize=(10, 8), constrained_layout=True)
    y = np.arange(len(top))

    for i, row in enumerate(top.itertuples()):
        ax.plot([row.male_per_10k_words, row.female_per_10k_words], [i, i],
                color="#cccccc", linewidth=1.2, zorder=1)

    ax.scatter(top["male_per_10k_words"],   y, color=C_MALE,   s=65, zorder=3,
               label="Male killers")
    ax.scatter(top["female_per_10k_words"], y, color=C_FEMALE, s=65, zorder=3,
               label="Female killers", marker="D")

    ax.set_yticks(y)
    ax.set_yticklabels(top["token"])
    ax.set_xlabel("Per 10,000 corpus words")
    ax.xaxis.grid(True, linestyle="--", alpha=0.35, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(
        "Adjective frequency comparison — top shared adjectives by combined rate\n"
        f"(adjectives appearing in both corpora; rate per 10,000 corpus words; n={top_n})",
        loc="left", fontsize=11, fontweight="bold",
    )
    ax.legend(frameon=False, markerscale=1.2)

    out = FIG_DIR / "fig2_top_adjectives_dotplot.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {out.name}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3 — Most distinctive adjectives (diverging log-odds)
# ─────────────────────────────────────────────────────────────────────────────
def fig_distinctive_adjectives(top_n: int = 16) -> Path:
    top_male   = log_df.head(top_n).copy()
    top_female = log_df.tail(top_n).copy().sort_values("z_score")
    plot_df    = pd.concat([top_female, top_male], ignore_index=True)

    fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)
    colors = [C_FEMALE if z < 0 else C_MALE for z in plot_df["z_score"]]
    ax.barh(plot_df["token"], plot_df["z_score"], color=colors, height=0.65, zorder=3)
    ax.axvline(0, color="#333333", linewidth=0.9)
    ax.xaxis.grid(True, linestyle="--", alpha=0.35, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel(
        "Smoothed log-odds z-score\n"
        "(more distinctive of female killers  <--  0  -->  more distinctive of male killers)",
        fontsize=9.5,
    )
    ax.set_title(
        f"Most distinctive adjectives — macro corpus\n"
        f"(male: {MALE_WORDS:,} words; female: {FEMALE_WORDS:,} words; "
        f"top {top_n} each side)",
        loc="left", fontsize=11, fontweight="bold",
    )
    male_patch   = mpatches.Patch(color=C_MALE,   label="Male killers")
    female_patch = mpatches.Patch(color=C_FEMALE, label="Female killers")
    ax.legend(handles=[male_patch, female_patch], frameon=False, loc="lower right")

    out = FIG_DIR / "fig3_distinctive_adjectives.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {out.name}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Figure 4 — Exclusive adjectives: those appearing in only one corpus
# Shows top 15 per corpus sorted by rate, side-by-side panels, matched x-scale.
# ─────────────────────────────────────────────────────────────────────────────
def fig_exclusive_adjectives(top_n: int = 15) -> Path:
    male_only   = log_df[log_df["female_count"] == 0].nlargest(top_n, "male_per_10k_words")
    female_only = log_df[log_df["male_count"]   == 0].nlargest(top_n, "female_per_10k_words")

    x_max = max(male_only["male_per_10k_words"].max(),
                female_only["female_per_10k_words"].max()) * 1.12

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)

    male_sorted = male_only.sort_values("male_per_10k_words")
    ax1.barh(male_sorted["token"], male_sorted["male_per_10k_words"],
             color=C_MALE, height=0.65, zorder=3)
    ax1.set_xlim(0, x_max)
    ax1.set_xlabel("Per 10,000 corpus words")
    ax1.xaxis.grid(True, linestyle="--", alpha=0.35, zorder=0)
    ax1.set_axisbelow(True)
    ax1.set_title(f"A  Male-exclusive adjectives\n(not attested in female corpus; top {top_n})",
                  loc="left", fontweight="bold", fontsize=11)

    female_sorted = female_only.sort_values("female_per_10k_words")
    ax2.barh(female_sorted["token"], female_sorted["female_per_10k_words"],
             color=C_FEMALE, height=0.65, zorder=3)
    ax2.set_xlim(0, x_max)
    ax2.set_xlabel("Per 10,000 corpus words")
    ax2.xaxis.grid(True, linestyle="--", alpha=0.35, zorder=0)
    ax2.set_axisbelow(True)
    ax2.set_title(f"B  Female-exclusive adjectives\n(not attested in male corpus; top {top_n})",
                  loc="left", fontweight="bold", fontsize=11)

    fig.suptitle(
        "Adjectives exclusive to each corpus (zero occurrences in the other)\n"
        "Rate per 10,000 corpus words; x-axis matched across panels",
        fontsize=11, fontweight="bold", x=0.01, ha="left",
    )

    out = FIG_DIR / "fig4_exclusive_adjectives.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {out.name}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Figure 5 — Corpus divergence panel (JSD + Jaccard)
# ─────────────────────────────────────────────────────────────────────────────
def fig_corpus_divergence() -> Path:
    jsd = float(_sim_raw.loc[_sim_raw["metric"] == "jensen_shannon_divergence", "value"].iloc[0])
    jac = float(_sim_raw.loc[_sim_raw["metric"] == "jaccard_vocab_overlap",      "value"].iloc[0])

    # Provide micro reference values for context if available
    micro_sim_path = Path("/Users/josejuan/Desktop/Igas Code/micro_analysis_outputs/micro_similarity_metrics.csv")
    if micro_sim_path.exists():
        micro_sim = pd.read_csv(micro_sim_path)
        jsd_gen = float(micro_sim.loc[(micro_sim["analysis"] == "general_adjectives") &
                                      (micro_sim["metric"] == "jensen_shannon_divergence"), "value"].iloc[0])
        jsd_sub = float(micro_sim.loc[(micro_sim["analysis"] == "subject_adjectives") &
                                      (micro_sim["metric"] == "jensen_shannon_divergence"), "value"].iloc[0])
        jac_gen = float(micro_sim.loc[(micro_sim["analysis"] == "general_adjectives") &
                                      (micro_sim["metric"] == "jaccard_vocab_overlap"), "value"].iloc[0])
        jac_sub = float(micro_sim.loc[(micro_sim["analysis"] == "subject_adjectives") &
                                      (micro_sim["metric"] == "jaccard_vocab_overlap"), "value"].iloc[0])
        categories = [
            "Macro\n(all killers)",
            "Micro: general\n(Shipman & Allitt)",
            "Micro: subject\n(named sentences)",
        ]
        jsd_vals = [jsd,     jsd_gen, jsd_sub]
        jac_vals = [jac,     jac_gen, jac_sub]
        colours  = ["#95a5a6", "#5d6d8a", C_MALE]
    else:
        categories = ["Macro\n(all killers, adj. only)"]
        jsd_vals   = [jsd]
        jac_vals   = [jac]
        colours    = ["#95a5a6"]

    x = np.arange(len(categories))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)

    b1 = ax1.bar(x, jsd_vals, color=colours, zorder=3, width=0.5)
    for bar, val in zip(b1, jsd_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.01,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontsize=9)
    ax1.set_ylabel("Jensen-Shannon divergence\n(0 = identical, 1 = maximally different)")
    ax1.set_ylim(0, 1.05)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.35, zorder=0)
    ax1.set_axisbelow(True)
    ax1.set_title("A  Corpus divergence (JSD)", loc="left", fontweight="bold")

    b2 = ax2.bar(x, jac_vals, color=colours, zorder=3, width=0.5)
    for bar, val in zip(b2, jac_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.003,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories, fontsize=9)
    ax2.set_ylabel("Jaccard vocabulary overlap\n(0 = no shared vocabulary)")
    ax2.set_ylim(0, max(jac_vals) * 1.35)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.35, zorder=0)
    ax2.set_axisbelow(True)
    ax2.set_title("B  Vocabulary overlap (Jaccard)", loc="left", fontweight="bold")

    fig.suptitle(
        "Corpus divergence — adjective vocabulary (macro stage)\n"
        "Higher JSD and lower Jaccard = greater linguistic distance between sub-corpora",
        fontsize=11, fontweight="bold", x=0.01, ha="left",
    )

    out = FIG_DIR / "fig5_corpus_divergence.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {out.name}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Run all
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\nGenerating tables …")
    make_tables()

    print("\nGenerating figures …")
    fig_corpus_overview()
    fig_top_adjectives_dotplot()
    fig_distinctive_adjectives()
    fig_exclusive_adjectives()
    fig_corpus_divergence()

    print(f"\nTables → {TABLE_DIR}")
    print(f"Figures → {FIG_DIR}")
