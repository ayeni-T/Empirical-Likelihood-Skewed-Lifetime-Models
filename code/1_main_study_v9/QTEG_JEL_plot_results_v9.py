"""
QTEG_JEL_plot_results_v9.py
===========================
All figures for the v9 rerun of
  "Empirical Likelihood Inference for Skewed Lifetime Models:
   A Jackknife Approach for the QTEG Distribution"
  Taiwo Michael Ayeni and Yichuan Zhao, Georgia State University, 2026

Reads (from results/, produced by QTEG_JEL_Arctic_v9.py):
  QTEG_JEL_v9_results.csv     (--merge)
  QTEG_JEL_v9_timing.csv      (--merge)
  QTEG_JEL_v9_realdata.json   (--realdata)

Writes results/figures/<name>.pdf and .png (300 dpi).

Figures
  Coverage (95%) and average length, correctly specified Sc. 1-3
    fig_cp_alpha, fig_cp_beta, fig_al_alpha, fig_al_beta
  Survival S(t0) at S = 0.9, 0.5, 0.1 (rows) for Sc. 1-3 (columns)
    fig_cp_surv, fig_al_surv
  All nominal levels (90/95/99), Sc. 1-3
    fig_cp_alpha_all_nominals, fig_cp_beta_all_nominals, fig_cp_surv_all_nominals
  Additional designs Sc. 4-9 (heavier skew, misspecification, large shape)
    fig_extra_alpha, fig_extra_beta, fig_extra_surv
  Joint (alpha, beta) region: coverage and area relative to the NA ellipse
    fig_joint_cp, fig_joint_area
  Tuning-constant sensitivity (95%): BAJEL / log-BAJEL s, VCJEL floor
    fig_sensitivity
  Diagnostics: pseudo-value kurtosis, estimator skewness, floor binding
    fig_diagnostics
  Computational cost
    fig_timing
  Survival, v9 additions: all eleven S(t0) methods; misspecified designs
    fig_cp_surv_allmethods, fig_cp_surv_misspec
  Real data: intervals for alpha, beta, S(t0); survival at fitted quantiles
    fig_realdata, fig_realdata_surv

Paper set (--paper): the two figures used in the manuscript
  paper_fig1_cp_par      CP for alpha (top) and beta (bottom), Sc. 1-3
  paper_fig2_cp_surv     S(t0) = 0.9, 0.5, 0.1, Sc. 1-3 averaged: CP (top), length / NA (bottom);
                         NA, SW, JEL, logit-BAJEL, LL-BAJEL, LL-VCJEL, LL-VCBAJEL
Supplementary (made with the default run): supp_extra (Sc. 4-9), supp_joint, supp_timing,
  supp_realdata, supp_surv_heatmap

Usage
  python QTEG_JEL_plot_results_v9.py                 # every figure
  python QTEG_JEL_plot_results_v9.py --only fig_cp_alpha fig_timing
  python QTEG_JEL_plot_results_v9.py --results path/to/results
  python QTEG_JEL_plot_results_v9.py --paper           # the two manuscript figures
"""

import os, json, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "legend.framealpha": 0.9, "legend.edgecolor": "0.75",
    "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "--", "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "lines.linewidth": 1.3, "lines.markersize": 4.2, "pdf.fonttype": 42, "ps.fonttype": 42,
})

# ── Method registry: label -> (column key, colour, line style, marker) ──
M = {
    "NA":           ("na",          "#2171b5", "-",           "s"),
    "log-NA":       ("logna",       "#6baed6", (0, (5, 2)),   "s"),
    "SW":           ("sw",          "#525252", "-",           "x"),
    "log-SW":       ("logsw",       "#969696", (0, (5, 2)),   "x"),
    "JEL":          ("jel",         "#238b45", "--",          "o"),
    "BAJEL":        ("bajel",       "#d94801", "-.",          "^"),
    "log-JEL":      ("logjel",      "#74c476", (0, (1, 1)),   "v"),
    "log-BAJEL":    ("logbajel",    "#b2182b", "-",           "P"),
    "VCJEL":        ("vcjel",       "#8b2be2", ":",           "D"),
    "logit-JEL":    ("logitjel",    "#c49a00", (0, (1, 1)),   "v"),
    "logit-BAJEL":  ("logitbajel",  "#e7298a", "-",           "*"),
    # tail-matched log-log survival intervals (v9)
    "LL-JEL":       ("lljel",       "#66c2a4", (0, (1, 1)),   "o"),
    "LL-BAJEL":     ("llbajel",     "#00441b", "-",           "h"),
    "LL-VCJEL":     ("llvcjel",     "#807dba", (0, (3, 1, 1, 1)), "d"),
    "LL-VCBAJEL":   ("llvcbajel",   "#ff7f00", "-",           "p"),
    # sensitivity variants
    "BAJEL s=1.5":      ("bajel_s15",    "#fdae6b", "-.", "^"),
    "BAJEL s=1.9":      ("bajel",        "#d94801", "-.", "^"),
    "BAJEL s=2.5":      ("bajel_s25",    "#7f2704", "-.", "^"),
    "log-BAJEL s=1.5":  ("logbajel_s15", "#fc9272", "-",  "P"),
    "log-BAJEL s=1.9":  ("logbajel",     "#b2182b", "-",  "P"),
    "log-BAJEL s=2.5":  ("logbajel_s25", "#67000d", "-",  "P"),
    "VCJEL floor 0.1":  ("vcjel_f01",    "#bcbddc", ":",  "D"),
    "VCJEL floor 0.3":  ("vcjel",        "#8b2be2", ":",  "D"),
    "VCJEL floor 0.5":  ("vcjel_f05",    "#3f007d", ":",  "D"),
}
PAR_MAIN  = ["NA", "log-NA", "SW", "JEL", "BAJEL", "log-BAJEL", "VCJEL"]
PAR_ALL   = ["NA", "log-NA", "SW", "log-SW", "JEL", "BAJEL", "log-JEL", "log-BAJEL", "VCJEL"]
SURV_MAIN = ["NA", "SW", "JEL", "logit-BAJEL", "LL-BAJEL", "LL-VCJEL", "LL-VCBAJEL"]
SURV_ALL  = ["NA", "SW", "JEL", "BAJEL", "VCJEL", "logit-JEL", "logit-BAJEL",
             "LL-JEL", "LL-BAJEL", "LL-VCJEL", "LL-VCBAJEL"]
JOINT     = ["NA", "SW", "JEL", "BAJEL", "log-BAJEL"]
SURV_T    = [("s90", "S(t_0)=0.9"), ("s", "S(t_0)=0.5"), ("s10", "S(t_0)=0.1")]

SC_LABEL = {
    1: r"Sc. 1 ($\alpha=1.5$)", 2: r"Sc. 2 ($\alpha=2$)", 3: r"Sc. 3 ($\alpha=3$)",
    4: r"Sc. 4 ($\alpha=0.5$)", 5: r"Sc. 5 ($\alpha=1$)",
    6: r"Sc. 6 lognormal $\sqrt{Y}$$^\dagger$", 7: r"Sc. 7 contaminated$^\dagger$",
    8: r"Sc. 8 ($\alpha=5$)", 9: r"Sc. 9 ($\alpha=10$)",
}
DS = [("DS1: Bladder Cancer (n=128)", "DS1"), ("DS2: Boeing 720 (n=213)", "DS2"),
      ("DS3: Malignant Melanoma (n=205)", "DS3"), ("DS4: Guinea Pig Survival (n=72)", "DS4")]


def c(stat, label, target):
    return f"{stat}_{M[label][0]}_{target}"

def handles(labels):
    return [Line2D([0], [0], color=M[l][1], linestyle=M[l][2], marker=M[l][3], label=l)
            for l in labels]

def line(ax, x, y, label):
    ax.plot(x, y, color=M[label][1], linestyle=M[label][2], marker=M[label][3], label=label)

def xaxis_n(ax, ns):
    ax.set_xscale("log"); ax.set_xticks(ns)
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.xaxis.set_minor_locator(mticker.NullLocator())

def save(fig, name):
    for ext, kw in ((".pdf", {}), (".png", {"dpi": 300})):
        fig.savefig(os.path.join(FIG_DIR, name + ext), bbox_inches="tight", pad_inches=0.05, **kw)
    plt.close(fig); print("  saved", name)

def cp_limits(df, cols, nominal):
    v = pd.concat([df[k] for k in cols if k in df.columns]).dropna()
    lo = min(v.min() if len(v) else 100, 100*nominal - 3)
    hi = max(v.max() if len(v) else 0, 100*nominal + 2)
    return np.floor(lo - 0.5), min(100.5, np.ceil(hi + 0.5))


def grid(df, panels, methods, stat, nominal, title, name, ncols=3, shared_y=True, ylabel=None):
    """panels: list of (scenario, target, panel title)."""
    d = df[np.isclose(df.nominal, nominal)]
    nrows = int(np.ceil(len(panels)/ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.35*ncols + 0.6, 2.25*nrows + 0.7),
                             squeeze=False, sharey=(shared_y and stat == "cp"))
    if stat == "cp":
        ylim = cp_limits(d[d.scenario.isin({p[0] for p in panels})],
                         [c("cp", m, t) for m in methods for t in {p[1] for p in panels}], nominal)
    ns = sorted(d.n.unique())
    for k, (sc, tg, ttl) in enumerate(panels):
        ax = axes[k//ncols][k % ncols]
        dd = d[d.scenario == sc].sort_values("n")
        for m in methods:
            col = c(stat, m, tg)
            if col in dd.columns and dd[col].notna().any():
                line(ax, dd.n, dd[col], m)
        if stat == "cp":
            ax.axhline(100*nominal, color="k", lw=0.8, ls="--", zorder=0); ax.set_ylim(*ylim)
        xaxis_n(ax, ns); ax.set_title(ttl)
        if k % ncols == 0:
            ax.set_ylabel(ylabel or ("Coverage probability (%)" if stat == "cp" else "Average length"))
        if k//ncols == nrows - 1:
            ax.set_xlabel("Sample size $n$")
    for k in range(len(panels), nrows*ncols):
        axes[k//ncols][k % ncols].set_visible(False)
    fig.legend(handles=handles(methods), loc="lower center", ncol=min(len(methods), 7),
               bbox_to_anchor=(0.5, -0.01))
    if title:
        fig.suptitle(title, y=0.995)
    fig.tight_layout(rect=(0, 0.06 + 0.02*(len(methods) > 7), 1, 0.97 if title else 1))
    save(fig, name)


def surv_cp_length(df, scen, name, methods=None, average=True):
    """Survival: coverage (top) and average length relative to NA (bottom) against n,
    one column per time point.  average=True averages the designs in scen (Fig. 2);
    otherwise one column block per design (supplementary misspecified-design figure)."""
    methods = methods or SURV_MAIN
    d = df[np.isclose(df.nominal, 0.95) & df.scenario.isin(scen)]
    ns = sorted(d.n.unique())
    groups = [(None, d.groupby("n").mean(numeric_only=True).reset_index())] if average else \
             [(sc, d[d.scenario == sc].sort_values("n")) for sc in scen]
    cols = [(sc, g, k, lab) for sc, g in groups for k, lab in SURV_T]
    fig, axes = plt.subplots(2, len(cols), figsize=(2.45*len(cols) + 0.5, 5.0), squeeze=False)
    ylim = cp_limits(d, [c("cp", m, k) for m in methods for k, _ in SURV_T], 0.95)
    rmax = max(np.nanmax(g[f"al_{M[m][0]}_{k}"]/g[f"al_na_{k}"]) for _, g in groups for m in methods for k, _ in SURV_T)
    for j, (sc, g, k, lab) in enumerate(cols):
        for m in methods:
            line(axes[0][j], g.n, g[c("cp", m, k)], m)
            line(axes[1][j], g.n, g[f"al_{M[m][0]}_{k}"]/g[f"al_na_{k}"], m)
        axes[0][j].axhline(95, color="k", lw=0.8, ls="--", zorder=0); axes[0][j].set_ylim(*ylim)
        axes[1][j].axhline(1, color="k", lw=0.8, ls="--", zorder=0)
        axes[1][j].set_ylim(min(0.6, axes[1][j].get_ylim()[0]), max(1.2, rmax*1.05))
        axes[0][j].set_title((f"{SC_LABEL[sc]}\n" if sc else "") + f"${lab}$")
        axes[1][j].set_xlabel("Sample size $n$")
        for ax in axes[:, j]: xaxis_n(ax, ns)
        if j: axes[0][j].set_yticklabels([]); axes[1][j].set_yticklabels([])
    axes[0][0].set_ylabel("Coverage probability (%)"); axes[1][0].set_ylabel("Average length / NA length")
    for ax in axes[1]: ax.set_ylim(axes[1][0].get_ylim())
    fig.legend(handles=handles(methods), loc="lower center", ncol=min(len(methods), 7), bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1)); save(fig, name)


def surv_heatmap(df, name, methods=None):
    """Appendix Fig. A1: coverage minus 95 for every survival method, design and n."""
    from matplotlib.colors import TwoSlopeNorm
    methods = methods or SURV_ALL
    d = df[np.isclose(df.nominal, 0.95)]
    scen = sorted(d.scenario.unique()); ns = sorted(d.n.unique())
    cols = [(sc, n) for sc in scen for n in ns]
    fig, axes = plt.subplots(3, 1, figsize=(9.4, 9.0), gridspec_kw=dict(hspace=0.32))
    for a, (k, lab) in zip(axes, SURV_T):
        Z = np.array([[float(d[(d.scenario == sc) & (d.n == n)][c("cp", m, k)].iloc[0]) - 95 for sc, n in cols]
                      for m in methods])
        im = a.imshow(Z, cmap="RdBu", norm=TwoSlopeNorm(0, -15, 15), aspect="auto")
        a.grid(False)
        a.set_yticks(range(len(methods))); a.set_yticklabels(methods, fontsize=7)
        a.set_xticks(range(len(cols))); a.set_xticklabels([n for _, n in cols], fontsize=5.5, rotation=90)
        for i in range(1, len(scen)): a.axvline(len(ns)*i - 0.5, color="k", lw=0.8)
        for i in (4, 6): a.axhline(i + 0.5, color="0.4", lw=0.5, ls=":")
        for i, sc in enumerate(scen):
            a.text(len(ns)*i + (len(ns) - 1)/2, -0.9, f"Sc. {sc}" + (r"$^\dagger$" if sc in (6, 7) else ""),
                   ha="center", va="bottom", fontsize=7)
        for (i, jj), v in np.ndenumerate(Z):
            if abs(v) >= 5: a.text(jj, i, f"{v:+.0f}", ha="center", va="center", fontsize=4.5,
                                   color="w" if abs(v) >= 9 else "k")
        a.set_ylabel(f"${lab}$", fontsize=8)
    axes[-1].set_xlabel("Sample size $n$ within each design")
    cb = fig.colorbar(im, ax=axes, shrink=0.55, pad=0.01); cb.set_label("Coverage $-$ 95 (percentage points)")
    save(fig, name)


def all_nominals(df, target, methods, scen, label, name):
    noms = sorted(df.nominal.unique()); ns = sorted(df.n.unique())
    fig, axes = plt.subplots(len(noms), len(scen), figsize=(2.35*len(scen) + 0.6, 2.1*len(noms) + 0.7),
                             squeeze=False, sharex=True)
    for r, nom in enumerate(noms):
        d = df[np.isclose(df.nominal, nom) & df.scenario.isin(scen)]
        ylim = cp_limits(d, [c("cp", m, target) for m in methods], nom)
        for j, sc in enumerate(scen):
            ax = axes[r][j]; dd = d[d.scenario == sc].sort_values("n")
            for m in methods:
                if c("cp", m, target) in dd.columns: line(ax, dd.n, dd[c("cp", m, target)], m)
            ax.axhline(100*nom, color="k", lw=0.8, ls="--", zorder=0); ax.set_ylim(*ylim); xaxis_n(ax, ns)
            if r == 0: ax.set_title(SC_LABEL[sc])
            if j == 0: ax.set_ylabel(f"CP (%), {nom:.0%} level")
            if r == len(noms) - 1: ax.set_xlabel("Sample size $n$")
    fig.legend(handles=handles(methods), loc="lower center", ncol=min(len(methods), 7), bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f"Coverage probability for {label} at the 90%, 95% and 99% levels", y=0.995)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97)); save(fig, name)


def joint_area(df, name):
    d = df[np.isclose(df.nominal, 0.95)]; scen = sorted(d.scenario.unique()); ns = sorted(d.n.unique())
    ncols = 3; nrows = int(np.ceil(len(scen)/ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.35*ncols + 0.6, 2.2*nrows + 0.7), squeeze=False, sharey=True)
    for k, sc in enumerate(scen):
        ax = axes[k//ncols][k % ncols]; dd = d[d.scenario == sc].sort_values("n")
        base = dd["area95_na_joint"]
        for m in JOINT:
            col = f"area95_{M[m][0]}_joint"
            if col in dd.columns: line(ax, dd.n, dd[col]/base, m)
        ax.axhline(1, color="k", lw=0.8, ls="--", zorder=0); xaxis_n(ax, ns); ax.set_title(SC_LABEL[sc])
        if k % ncols == 0: ax.set_ylabel("Area / NA area")
        if k//ncols == nrows - 1: ax.set_xlabel("Sample size $n$")
    for k in range(len(scen), nrows*ncols): axes[k//ncols][k % ncols].set_visible(False)
    fig.legend(handles=handles(JOINT), loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(r"Average area of 95% joint regions for $(\alpha,\beta)$, relative to the NA ellipse", y=0.995)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97)); save(fig, name)


def joint_combined(df, name, scen=(1, 3, 6, 7)):
    d = df[np.isclose(df.nominal, 0.95)]; ns = sorted(d.n.unique()); scen = [x for x in scen if x in d.scenario.unique()]
    fig, axes = plt.subplots(2, len(scen), figsize=(2.3*len(scen) + 0.5, 4.9), squeeze=False)
    ylim = cp_limits(d[d.scenario.isin(scen)], [c("cp", m, "joint") for m in JOINT], 0.95)
    for j, sc in enumerate(scen):
        dd = d[d.scenario == sc].sort_values("n")
        for m in JOINT:
            line(axes[0][j], dd.n, dd[c("cp", m, "joint")], m)
            line(axes[1][j], dd.n, dd[f"area95_{M[m][0]}_joint"]/dd["area95_na_joint"], m)
        axes[0][j].axhline(95, color="k", lw=0.8, ls="--", zorder=0); axes[0][j].set_ylim(*ylim)
        axes[1][j].axhline(1, color="k", lw=0.8, ls="--", zorder=0)
        axes[0][j].set_title(SC_LABEL[sc]); axes[1][j].set_xlabel("Sample size $n$")
        for ax in axes[:, j]: xaxis_n(ax, ns)
        if j: axes[0][j].set_yticklabels([])
    axes[0][0].set_ylabel("Coverage probability (%)"); axes[1][0].set_ylabel("Area / NA area")
    fig.legend(handles=handles(JOINT), loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1)); save(fig, name)


def timing_relative(tim, name):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8), sharey=True)
    for ax, (tg, lab, ms) in zip(axes, (("alpha", r"$\alpha$", ["JEL", "BAJEL", "log-BAJEL", "VCJEL"]),
                                        ("S(t0)", r"$S(t_0)$", ["JEL", "logit-BAJEL", "LL-BAJEL", "LL-VCBAJEL"]))):
        g = tim[tim.target == tg].groupby("n").median(numeric_only=True).reset_index()
        for m in ms:
            line(ax, g.n, g[f"{M[m][0]}_rel_to_na"], m)
        xaxis_n(ax, sorted(g.n)); ax.set_title(lab); ax.set_xlabel("Sample size $n$")
    axes[0].set_ylabel("Cost relative to NA")
    labs = ["JEL", "BAJEL", "log-BAJEL", "VCJEL", "logit-BAJEL", "LL-BAJEL", "LL-VCBAJEL"]
    fig.legend(handles=handles(labs), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.1, 1, 1)); save(fig, name)


def sensitivity(df, name):
    d = df[np.isclose(df.nominal, 0.95)]; ns = sorted(d.n.unique())
    rows = [("BAJEL", ["BAJEL s=1.5", "BAJEL s=1.9", "BAJEL s=2.5"], "a"),
            ("log-BAJEL", ["log-BAJEL s=1.5", "log-BAJEL s=1.9", "log-BAJEL s=2.5"], "a"),
            ("VCJEL", ["VCJEL floor 0.1", "VCJEL floor 0.3", "VCJEL floor 0.5"], "s")]
    scen = [s for s in (1, 3, 6, 9) if s in d.scenario.unique()]
    fig, axes = plt.subplots(3, len(scen), figsize=(2.35*len(scen) + 0.6, 7.4), squeeze=False, sharey="row")
    for r, (lab, ms, tg) in enumerate(rows):
        ylim = cp_limits(d[d.scenario.isin(scen)], [c("cp", m, tg) for m in ms], 0.95)
        for j, sc in enumerate(scen):
            ax = axes[r][j]; dd = d[d.scenario == sc].sort_values("n")
            for m in ms:
                if c("cp", m, tg) in dd.columns: line(ax, dd.n, dd[c("cp", m, tg)], m)
            ax.axhline(95, color="k", lw=0.8, ls="--", zorder=0); ax.set_ylim(*ylim); xaxis_n(ax, ns)
            if r == 0: ax.set_title(SC_LABEL[sc])
            if j == 0: ax.set_ylabel(f"CP (%), {lab}" + (r" for $\alpha$" if tg == "a" else r" for $S(t_0)$=0.5"))
            if r == 2: ax.set_xlabel("Sample size $n$")
        axes[r][-1].legend(handles=handles(ms), loc="lower right", fontsize=7)
    fig.suptitle("Sensitivity to the tuning constants (95% level)", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); save(fig, name)


def diagnostics(df, name):
    d = df[np.isclose(df.nominal, 0.95)]; scen = sorted(d.scenario.unique()); ns = sorted(d.n.unique())
    cmap = plt.get_cmap("tab10")
    panels = [("mean_kurt_pv_a", r"Mean kurtosis of $\alpha$ pseudo-values"),
              ("mean_kurt_pv_s", r"Mean kurtosis of $S(t_0)$=0.5 pseudo-values"),
              ("skew_est_a", r"Skewness of $\hat\alpha$"),
              ("skew_estlog_a", r"Skewness of $\log\hat\alpha$"),
              ("pct_floorhit_03_a", r"VCJEL floor 0.3 binding, $\alpha$ (%)"),
              ("mean_n1mrho_s", r"$n(1-\rho_n)$, $S(t_0)$=0.5")]
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 5.0))
    for ax, (col, ttl) in zip(axes.flat, panels):
        for k, sc in enumerate(scen):
            dd = d[d.scenario == sc].sort_values("n")
            if col in dd.columns: ax.plot(dd.n, dd[col], marker="o", ms=3, color=cmap(k % 10), label=f"Sc. {sc}")
        xaxis_n(ax, ns); ax.set_title(ttl, fontsize=8.5); ax.set_xlabel("Sample size $n$")
    axes[0][0].legend(fontsize=6.5, ncol=2)
    fig.tight_layout(); save(fig, name)


def timing(tim, name):
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9), sharey=True)
    for ax, (tg, lab, ms) in zip(axes, (("alpha", r"$\alpha$", PAR_MAIN), ("beta", r"$\beta$", PAR_MAIN),
                                        ("S(t0)", r"$S(t_0)$", SURV_MAIN))):
        g = tim[tim.target == tg].groupby("n").median(numeric_only=True).reset_index()
        for m in ms:
            col = f"{M[m][0]}_ms"
            if col in g.columns and g[col].notna().any(): line(ax, g.n, g[col], m)
        ax.set_yscale("log"); xaxis_n(ax, sorted(g.n))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_title(lab); ax.set_xlabel("Sample size $n$")
    axes[0].set_ylabel("Median time per 95% interval (ms)")
    labs = list(dict.fromkeys(PAR_MAIN + SURV_MAIN))
    fig.legend(handles=handles(labs), loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.1, 1, 1)); save(fig, name)


def realdata(rd, name):
    rows = [(r"$\alpha$", "ci_alpha", ("fit", "alpha"), PAR_MAIN),
            (r"$\beta$", "ci_beta", ("fit", "beta"), PAR_MAIN),
            (r"$S(t_0)$", None, None, SURV_MAIN)]
    xs = np.arange(len(DS))
    fig, axes = plt.subplots(3, 2, figsize=(7.4, 8.0))
    axes[0][0].set_title("95% interval (bar) and estimate (black)"); axes[0][1].set_title("Interval width")
    for r, (lab, key, pe, ms) in enumerate(rows):
        aci, aw = axes[r]; off = np.linspace(-0.36, 0.36, len(ms))
        for j, m in enumerate(ms):
            lo, hi = [], []
            for k, _ in DS:
                ci = (rd[k][key][M[m][0]] if key else rd[k]["survival"]["t0"][M[m][0]])
                lo.append(ci[0]); hi.append(ci[1])
            lo, hi = np.array(lo, float), np.array(hi, float)
            aci.vlines(xs + off[j], lo, hi, color=M[m][1], linestyle=M[m][2], lw=1.5)
            aci.plot(xs + off[j], (lo + hi)/2, ls="none", marker=M[m][3], color=M[m][1], ms=3.5)
            line(aw, xs, hi - lo, m)
        est = [rd[k][pe[0]][pe[1]] if pe else rd[k]["survival"]["t0"]["psi_hat"] for k, _ in DS]
        aci.hlines(est, xs - 0.45, xs + 0.45, color="k", lw=1.0, zorder=5); aci.set_ylabel(lab)
        for ax in (aci, aw): ax.set_xticks(xs); ax.set_xticklabels([s for _, s in DS])
    labs = list(dict.fromkeys(PAR_MAIN + SURV_MAIN))
    fig.legend(handles=handles(labs) + [Line2D([0], [0], color="k", label="Estimate")],
               loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1)); save(fig, name)


def realdata_surv(rd, name):
    levels = [("fitted_s90", "fitted S = 0.9"), ("fitted_s", "fitted S = 0.5"), ("fitted_s10", "fitted S = 0.1")]
    xs = np.arange(len(DS)); off = np.linspace(-0.36, 0.36, len(SURV_MAIN))
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.0), sharey=False)
    for ax, (lv, ttl) in zip(axes, levels):
        for j, m in enumerate(SURV_MAIN):
            lo = np.array([rd[k]["survival"][lv][M[m][0]][0] for k, _ in DS], float)
            hi = np.array([rd[k]["survival"][lv][M[m][0]][1] for k, _ in DS], float)
            ax.vlines(xs + off[j], lo, hi, color=M[m][1], linestyle=M[m][2], lw=1.5)
        ax.hlines([rd[k]["survival"][lv]["psi_hat"] for k, _ in DS], xs - 0.45, xs + 0.45, color="k", lw=1.0)
        ax.set_xticks(xs); ax.set_xticklabels([s for _, s in DS]); ax.set_title(ttl)
    axes[0].set_ylabel(r"95% interval for $S(t_0)$")
    fig.legend(handles=handles(SURV_MAIN), loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=(0, 0.1, 1, 1)); save(fig, name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    ap.add_argument("--only", nargs="*", help="figure names to make (default: all)")
    ap.add_argument("--paper", action="store_true", help="make the two manuscript figures")
    a = ap.parse_args()
    R = a.results; FIG_DIR = os.path.join(R, "figures"); os.makedirs(FIG_DIR, exist_ok=True)
    df = pd.read_csv(os.path.join(R, "QTEG_JEL_v9_results.csv"))
    tim_f = os.path.join(R, "QTEG_JEL_v9_timing.csv"); rd_f = os.path.join(R, "QTEG_JEL_v9_realdata.json")
    tim = pd.read_csv(tim_f) if os.path.exists(tim_f) else None
    rd = json.load(open(rd_f)) if os.path.exists(rd_f) else None
    S13 = [s for s in (1, 2, 3) if s in df.scenario.unique()]
    EXTRA = [s for s in (4, 5, 6, 7, 8, 9) if s in df.scenario.unique()]
    surv_panels = [(sc, t, f"{SC_LABEL[sc]}, ${lab}$") for t, lab in SURV_T for sc in S13]
    jobs = {
        "fig_cp_alpha": lambda: grid(df, [(s, "a", SC_LABEL[s]) for s in S13], PAR_MAIN, "cp", 0.95,
                                     r"Coverage probability for $\alpha$ (95% level)", "fig_cp_alpha"),
        "fig_cp_beta":  lambda: grid(df, [(s, "b", SC_LABEL[s]) for s in S13], PAR_MAIN, "cp", 0.95,
                                     r"Coverage probability for $\beta$ (95% level)", "fig_cp_beta"),
        "fig_al_alpha": lambda: grid(df, [(s, "a", SC_LABEL[s]) for s in S13], PAR_MAIN, "al", 0.95,
                                     r"Average length for $\alpha$ (95% level)", "fig_al_alpha", shared_y=False),
        "fig_al_beta":  lambda: grid(df, [(s, "b", SC_LABEL[s]) for s in S13], PAR_MAIN, "al", 0.95,
                                     r"Average length for $\beta$ (95% level)", "fig_al_beta", shared_y=False),
        "fig_cp_surv":  lambda: grid(df, surv_panels, SURV_MAIN, "cp", 0.95,
                                     r"Coverage probability for $S(t_0)$ (95% level)", "fig_cp_surv"),
        "fig_al_surv":  lambda: grid(df, surv_panels, SURV_MAIN, "al", 0.95,
                                     r"Average length for $S(t_0)$ (95% level)", "fig_al_surv", shared_y=False),
        "fig_cp_surv_allmethods": lambda: grid(df, surv_panels, SURV_ALL, "cp", 0.95,
                                     r"Coverage probability for $S(t_0)$, all methods (95% level)", "fig_cp_surv_allmethods"),
        "fig_cp_surv_misspec": lambda: surv_cp_length(df, [s for s in (6, 7) if s in df.scenario.unique()],
                                     "fig_cp_surv_misspec", average=False),
        "fig_cp_surv_allmethods_len": lambda: surv_cp_length(df, S13, "fig_cp_surv_allmethods_len", methods=SURV_ALL),
        "fig_cp_alpha_all_nominals": lambda: all_nominals(df, "a", PAR_MAIN, S13, r"$\alpha$", "fig_cp_alpha_all_nominals"),
        "fig_cp_beta_all_nominals":  lambda: all_nominals(df, "b", PAR_MAIN, S13, r"$\beta$", "fig_cp_beta_all_nominals"),
        "fig_cp_surv_all_nominals":  lambda: all_nominals(df, "s", SURV_MAIN, S13, r"$S(t_0)=0.5$", "fig_cp_surv_all_nominals"),
        "fig_extra_alpha": lambda: grid(df, [(s, "a", SC_LABEL[s]) for s in EXTRA], PAR_MAIN, "cp", 0.95,
                                        r"Coverage probability for $\alpha$, Sc. 4-9 (95% level)", "fig_extra_alpha"),
        "fig_extra_beta":  lambda: grid(df, [(s, "b", SC_LABEL[s]) for s in EXTRA], PAR_MAIN, "cp", 0.95,
                                        r"Coverage probability for $\beta$, Sc. 4-9 (95% level)", "fig_extra_beta"),
        "fig_extra_surv":  lambda: grid(df, [(s, "s", SC_LABEL[s]) for s in EXTRA], SURV_MAIN, "cp", 0.95,
                                        r"Coverage probability for $S(t_0)=0.5$, Sc. 4-9 (95% level)", "fig_extra_surv"),
        "fig_joint_cp": lambda: grid(df, [(s, "joint", SC_LABEL[s]) for s in sorted(df.scenario.unique())], JOINT,
                                     "cp", 0.95, r"Coverage probability of 95% joint regions for $(\alpha,\beta)$",
                                     "fig_joint_cp"),
        "fig_joint_area": lambda: joint_area(df, "fig_joint_area"),
        "fig_sensitivity": lambda: sensitivity(df, "fig_sensitivity"),
        "fig_diagnostics": lambda: diagnostics(df, "fig_diagnostics"),
        "fig_timing": lambda: timing(tim, "fig_timing") if tim is not None else print("  no timing CSV"),
        "fig_realdata": lambda: realdata(rd, "fig_realdata") if rd else print("  no real-data JSON"),
        "fig_realdata_surv": lambda: realdata_surv(rd, "fig_realdata_surv") if rd else print("  no real-data JSON"),
    }
    par_panels = [(s_, "a", SC_LABEL[s_] + r", $\alpha$") for s_ in S13] + [(s_, "b", SC_LABEL[s_] + r", $\beta$") for s_ in S13]
    ex_panels = ([(s_, "a", SC_LABEL[s_] + r", $\alpha$") for s_ in EXTRA] + [(s_, "b", SC_LABEL[s_] + r", $\beta$") for s_ in EXTRA])
    paper = {   # the two figures in the manuscript
        "paper_fig1_cp_par": lambda: grid(df, par_panels, PAR_MAIN, "cp", 0.95,
                                          None, "paper_fig1_cp_par"),
        "paper_fig2_cp_surv": lambda: surv_cp_length(df, S13, "paper_fig2_cp_surv"),
    }
    supp = {    # supplementary figures (earlier manuscript versions; GitHub only)
        "supp_extra": lambda: grid(df, ex_panels, PAR_MAIN, "cp", 0.95, None, "supp_extra"),
        "supp_joint": lambda: joint_combined(df, "supp_joint"),
        "supp_timing": lambda: timing_relative(tim, "supp_timing") if tim is not None else print("  no timing CSV"),
        "supp_realdata": lambda: realdata(rd, "supp_realdata") if rd else print("  no real-data JSON"),
        "supp_surv_heatmap": lambda: surv_heatmap(df, "supp_surv_heatmap"),
    }
    jobs.update(supp)
    jobs.update(paper)
    todo = a.only or (list(paper) if a.paper else [k for k in jobs if not k.startswith("paper_")])
    for k in todo:
        jobs[k]()
    print(f"figures -> {FIG_DIR}")
