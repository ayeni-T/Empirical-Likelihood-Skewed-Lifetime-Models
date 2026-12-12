#!/usr/bin/env python3
"""
QTEG_JEL_compare_analysis_v11.py  --  merge, tables and figures for the comparator study

Reads results/cmp_block_XX.npz written by QTEG_JEL_compare_v11.py and writes
  results/QTEG_JEL_v11_compare_summary.csv   CP, Monte Carlo SE, lengths, open/failed intervals,
                                             paired difference from the reference method and its
                                             paired Monte Carlo SE  sd(D_j)/sqrt(N)
  results/QTEG_JEL_v11_compare_joint.csv     joint-region coverage (same columns)
  results/QTEG_JEL_v11_compare_paired.csv    paired differences for every pair of paper methods
  tables/tab_compare_main.tex                main-text table (n = 15 and 50)
  tables/tab_compare_supp.tex                supplementary tables (all designs, all n)
  figures/paper_fig3_compare_par.{pdf,png}   alpha, beta: CP vs n
  figures/paper_fig4_compare_surv.{pdf,png}  S(t0) = 0.9 and 0.1: CP vs n

Reference methods for the paired differences: log-BAJEL (alpha, beta, joint), LL-BAJEL (S(t0)).

Usage
  python QTEG_JEL_compare_analysis_v11.py [--results results] [--out .]
"""
import os, glob, json, argparse
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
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

# label -> (key, colour, line style, marker); paper methods keep the colours of Figures 1-2
M = {
    "NA":          ("na",        "#2171b5", "-",              "s"),
    "log-NA":      ("logna",     "#6baed6", (0, (5, 2)),      "s"),
    "SW":          ("sw",        "#525252", "-",              "x"),
    "BAJEL":       ("bajel",     "#d94801", "-.",             "^"),
    "log-BAJEL":   ("logbajel",  "#b2182b", "-",              "P"),
    "logit-BAJEL": ("logitbajel", "#e7298a", "-",             "*"),
    "LL-BAJEL":    ("llbajel",   "#00441b", "-",              "h"),
    "LL-VCBAJEL":  ("llvcbajel", "#ff7f00", "-",              "p"),
    "JK-normal":   ("jkn",       "#9e9ac8", (0, (3, 1, 1, 1)), "<"),
    "log JK-normal": ("jknlog",  "#6a51a3", (0, (3, 1, 1, 1)), ">"),
    "Profile LR":  ("plr",       "#000000", (0, (4, 2)),      "o"),
    "Profile EL":  ("pel",       "#1b9e77", (0, (1, 1)),      "v"),
    "BA profile EL": ("bapel",   "#66a61e", (0, (5, 1)),      "d"),
    "PB percentile": ("pbperc",  "#a6761d", (0, (2, 2)),      "1"),
    "PB BCa":      ("pbbca",     "#a6761d", "-",              "2"),
    "NPB percentile": ("npbperc", "#e6ab02", (0, (2, 2)),     "3"),
    "NPB BCa":     ("npbbca",    "#e6ab02", "-",              "4"),
    "Wald cloglog": ("cllwald",  "#7570b3", (0, (1, 2)),      "D"),
    "Wald LL":     ("llwald",    "#4292c6", (0, (1, 2)),      "o"),
}
KEY2LAB = {v[0]: k for k, v in M.items()}
PAR_FIG = ["NA", "log-BAJEL", "log JK-normal", "Profile LR", "Profile EL", "BA profile EL",
           "PB BCa", "NPB BCa"]
SURV_FIG = ["NA", "LL-BAJEL", "LL-VCBAJEL", "Wald cloglog", "Profile LR", "Profile EL",
            "PB BCa", "NPB BCa"]
REF = {'a': 'logbajel', 'b': 'logbajel', 's90': 'llbajel', 's': 'llbajel', 's10': 'llbajel',
       'joint': 'logbajel'}
GROUPS = [("Sc. 1--3", [1, 2, 3]), ("Sc. 6", [6]), ("Sc. 10", [10])]


def load(results):
    rows, jrows, prow = [], [], []
    for f in sorted(glob.glob(os.path.join(results, 'cmp_block_*.npz'))):
        if f.endswith('_partial.npz'):
            continue
        z = np.load(f, allow_pickle=True); meta = json.loads(str(z['meta']))
        names = list(z['names']); cov, L = z['cover'], z['length']
        ok_rep = (cov >= 0).any(1)                       # replicates actually run
        cov, L = cov[ok_rep], L[ok_rep]
        names_pop = list(z['names_pop']); cpop = z['cover_pop'][ok_rep]
        jn = [s.replace('joint_', '') for s in z['names_joint']]; jc = z['jcov'][ok_rep]
        sc, n = meta['scenario'], meta['n']
        idx = {nm: i for i, nm in enumerate(names)}
        for i, nm in enumerate(names):
            m, t = nm.rsplit('_', 1)
            c = cov[:, i]; v = c >= 0; N = int(v.sum())
            l = L[:, i]; fin = np.isfinite(l)
            r = dict(scenario=sc, n=n, kind=meta['kind'], target=t, method=m, N=N,
                     fail=int((~v).sum()), cp=100*c[v].mean() if N else np.nan,
                     mcse=100*np.sqrt(c[v].mean()*(1 - c[v].mean())/N) if N else np.nan,
                     open_pct=100*np.mean(np.isinf(l[v])) if N else np.nan,
                     mean_len=float(np.nanmean(l[fin])) if fin.any() else np.nan,
                     med_len=float(np.nanmedian(np.where(np.isnan(l), np.inf, l)[v])) if N else np.nan)
            na = L[:, idx[f'na_{t}']]
            both = fin & np.isfinite(na)
            r['len_ratio_na'] = float(np.mean(l[both])/np.mean(na[both])) if both.any() else np.nan
            ref = idx[f'{REF[t]}_{t}']; cr = cov[:, ref]; pv = v & (cr >= 0)
            D = c[pv].astype(float) - cr[pv]
            r['diff_ref'] = 100*D.mean() if pv.any() else np.nan
            r['se_diff_ref'] = 100*D.std(ddof=1)/np.sqrt(pv.sum()) if pv.sum() > 1 else np.nan
            if f'{m}_{t}' in names_pop:
                cp_ = cpop[:, names_pop.index(f'{m}_{t}')]; vp = cp_ >= 0
                r['cp_pop'] = 100*cp_[vp].mean() if vp.any() else np.nan
            rows.append(r)
        jref = jn.index('logbajel')
        for i, m in enumerate(jn):
            c = jc[:, i]; v = c >= 0; N = int(v.sum()); pvj = v & (jc[:, jref] >= 0)
            D = c[pvj].astype(float) - jc[pvj, jref]
            jrows.append(dict(scenario=sc, n=n, kind=meta['kind'], target='joint', method=m, N=N,
                              fail=int((~v).sum()), cp=100*c[v].mean() if N else np.nan,
                              mcse=100*np.sqrt(c[v].mean()*(1 - c[v].mean())/N) if N else np.nan,
                              diff_ref=100*D.mean() if N else np.nan,
                              se_diff_ref=100*D.std(ddof=1)/np.sqrt(pvj.sum()) if pvj.sum() > 1 else np.nan))
        # every pair of paper methods, for ranking with paired uncertainty (review: paired MCSE)
        paper = {'a': ['na', 'logna', 'sw', 'bajel', 'logbajel'], 'b': ['na', 'logna', 'sw', 'bajel', 'logbajel'],
                 's90': ['na', 'sw', 'logitbajel', 'llbajel', 'llvcbajel'], 's': ['na', 'sw', 'logitbajel', 'llbajel', 'llvcbajel'],
                 's10': ['na', 'sw', 'logitbajel', 'llbajel', 'llvcbajel']}
        for t, ms in paper.items():
            for i1 in range(len(ms)):
                for i2 in range(i1 + 1, len(ms)):
                    c1, c2 = cov[:, idx[f'{ms[i1]}_{t}']], cov[:, idx[f'{ms[i2]}_{t}']]
                    v = (c1 >= 0) & (c2 >= 0); D = c1[v].astype(float) - c2[v]
                    prow.append(dict(scenario=sc, n=n, target=t, method1=ms[i1], method2=ms[i2], N=int(v.sum()),
                                     cp1=100*c1[v].mean(), cp2=100*c2[v].mean(), diff=100*D.mean(),
                                     se_paired=100*D.std(ddof=1)/np.sqrt(v.sum()),
                                     se_unpaired=100*np.sqrt((c1[v].var() + c2[v].var())/v.sum())))
    return pd.DataFrame(rows), pd.DataFrame(jrows), pd.DataFrame(prow)


def group_avg(df, scs, cols=('cp', 'len_ratio_na', 'open_pct')):
    d = df[df.scenario.isin(scs)]
    return d.groupby(['n', 'target', 'method'], as_index=False)[list(cols)].mean()

# ── tables ────────────────────────────────────────────────────────────

def fmt(v, d=1):
    return '--' if v is None or not np.isfinite(v) else f'{v:.{d}f}'

def main_table(df, jdf, path):
    par = ['na', 'logbajel', 'jknlog', 'plr', 'pel', 'bapel', 'pbbca', 'npbbca']
    surv = ['na', 'llbajel', 'llvcbajel', 'cllwald', 'plr', 'pel', 'bapel', 'pbbca', 'npbbca']
    ns = [15, 50]
    cols = [(g, n) for g, _ in GROUPS for n in ns]
    head = ' & ' + ' & '.join(rf'\multicolumn{{2}}{{c}}{{{g}}}' for g, _ in GROUPS) + r' & \multicolumn{2}{c}{Sc.~1--3, $n=15$}\\'
    sub = 'Method & ' + ' & '.join(rf'$n={n}$' for _ in GROUPS for n in ns) + r' & Length$\div$NA & Unbounded (\%)\\'
    cm = ''.join(rf'\cmidrule(lr){{{2+2*i}-{3+2*i}}}' for i in range(len(GROUPS) + 1))
    out = [r'\begin{table}[!htbp]\centering\small',
           r'\caption{Comparison with other interval methods: coverage (\%) of 95\% intervals. Sc.~1--3 are '
           r'averaged. Under misspecification (Sc.~6, 10) the target is the pseudo-true value. The last two '
           r'columns give, for Sc.~1--3 at $n=15$, the average length relative to NA (over finite intervals) '
           r'and the percentage of unbounded intervals. Every method uses the same 5,000 datasets per design; '
           r'paired Monte Carlo standard errors are in the Supplementary Material.}',
           r'\label{tab:compare}', r'\resizebox{\linewidth}{!}{%',
           r'\begin{tabular}{@{}l' + 'r'*len(cols) + 'rr@{}}', r'\toprule', head, cm, sub, r'\midrule']
    for panel, t, meths in ((r'A.\ $\alpha$', 'a', par), (r'B.\ $\beta$', 'b', par),
                            (r'C.\ $S(t_0)=0.1$', 's10', surv), (r'D.\ $S(t_0)=0.9$', 's90', surv)):
        out.append(rf'\multicolumn{{{len(cols)+3}}}{{@{{}}l}}{{\textit{{{panel}}}}}\\')
        for m in meths:
            vals = []
            for g, scs in GROUPS:
                ga = group_avg(df, scs)
                for n in ns:
                    r = ga[(ga.n == n) & (ga.target == t) & (ga.method == m)]
                    vals.append(fmt(r.cp.iloc[0]) if len(r) else '--')
            ga = group_avg(df, [1, 2, 3]); r = ga[(ga.n == 15) & (ga.target == t) & (ga.method == m)]
            lr = fmt(r.len_ratio_na.iloc[0], 2) if len(r) and r.open_pct.iloc[0] <= 0.5 else '--'
            op = fmt(r.open_pct.iloc[0]) if len(r) else '--'
            lab = KEY2LAB[m].replace('NA', 'NA' if t in ('a', 'b') else 'NA (logit)')
            out.append(lab + ' & ' + ' & '.join(vals) + f' & {lr} & {op}' + r'\\')
    out.append(rf'\multicolumn{{{len(cols)+3}}}{{@{{}}l}}{{\textit{{E.\ Joint region for $(\alpha,\beta)$}}}}\\')
    for m in ['na', 'logbajel', 'plr', 'pel', 'bapel']:
        vals = []
        for g, scs in GROUPS:
            gj = jdf[jdf.scenario.isin(scs)].groupby(['n', 'method'], as_index=False).cp.mean()
            for n in ns:
                r = gj[(gj.n == n) & (gj.method == m)]; vals.append(fmt(r.cp.iloc[0]) if len(r) else '--')
        out.append(KEY2LAB[m] + ' & ' + ' & '.join(vals) + r' & & \\')
    out += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
    open(path, 'w').write('\n'.join(out) + '\n')


def supp_table(df, jdf, path):
    out = []
    for t, lab in (('a', r'$\alpha$'), ('b', r'$\beta$'), ('s90', r'$S(t_0)=0.9$'), ('s', r'$S(t_0)=0.5$'),
                   ('s10', r'$S(t_0)=0.1$')):
        d = df[df.target == t]; meths = list(dict.fromkeys(d.method))
        scs = sorted(d.scenario.unique()); ns = sorted(d.n.unique())
        out += [r'\begin{table}[!htbp]\centering\scriptsize',
                rf'\caption{{Comparator study, {lab}: coverage (\%) and, in parentheses, the paired difference '
                rf'from {KEY2LAB[REF[t]]} with its paired Monte Carlo standard error, '
                rf'$\mathrm{{sd}}(D_j)/\sqrt N$.}}', rf'\label{{tab:supp_compare_{t}}}',
                r'\resizebox{\linewidth}{!}{%', r'\begin{tabular}{@{}ll' + 'l'*len(meths) + '@{}}', r'\toprule',
                'Sc. & $n$ & ' + ' & '.join(KEY2LAB[m] for m in meths) + r'\\', r'\midrule']
        for sc in scs:
            for n in ns:
                cells = []
                for m in meths:
                    r = d[(d.scenario == sc) & (d.n == n) & (d.method == m)]
                    if not len(r):
                        cells.append('--'); continue
                    r = r.iloc[0]
                    cells.append(fmt(r.cp) if m == REF[t] else f'{fmt(r.cp)} ({fmt(r.diff_ref)}, {fmt(r.se_diff_ref, 2)})')
                out.append(f'{sc} & {n} & ' + ' & '.join(cells) + r'\\')
            out.append(r'\addlinespace[2pt]')
        out += [r'\bottomrule', r'\end{tabular}}', r'\end{table}', '']
    open(path, 'w').write('\n'.join(out) + '\n')

# ── figures ───────────────────────────────────────────────────────────

def line(ax, x, y, lab):
    ax.plot(x, y, color=M[lab][1], linestyle=M[lab][2], marker=M[lab][3], label=lab)

def xaxis_n(ax, ns):
    ax.set_xscale('log'); ax.set_xticks(ns)
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter()); ax.xaxis.set_minor_locator(mticker.NullLocator())

def save(fig, figdir, name):
    for ext, kw in (('.pdf', {}), ('.png', {'dpi': 300})):
        fig.savefig(os.path.join(figdir, name + ext), bbox_inches='tight', pad_inches=0.05, **kw)
    plt.close(fig)

def fig_grid(df, targets, labels, figdir, name):
    fig, axes = plt.subplots(len(targets), len(GROUPS), figsize=(6.6, 2.2*len(targets)), sharex=True, squeeze=False)
    ns = sorted(df.n.unique())
    for i, (t, tl) in enumerate(targets):
        for j, (g, scs) in enumerate(GROUPS):
            ax = axes[i][j]; ga = group_avg(df, scs)
            for lab in labels:
                r = ga[(ga.target == t) & (ga.method == M[lab][0])].sort_values('n')
                if len(r): line(ax, r.n, r.cp, lab)
            ax.axhline(95, color='k', lw=0.8, ls='--', zorder=0); xaxis_n(ax, ns)
            ax.set_title(f'{g.replace("--", "–")}: {tl}')
            if j == 0: ax.set_ylabel('Coverage (%)')
            if i == len(targets) - 1: ax.set_xlabel('Sample size $n$')
    handles = [Line2D([0], [0], color=M[l][1], linestyle=M[l][2], marker=M[l][3], label=l) for l in labels]
    fig.legend(handles=handles, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.02 - 0.03*(len(targets) == 1)),
               frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); save(fig, figdir, name)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results'); ap.add_argument('--out', default='.')
    a = ap.parse_args()
    tabdir = os.path.join(a.out, 'tables'); figdir = os.path.join(a.out, 'figures')
    os.makedirs(tabdir, exist_ok=True); os.makedirs(figdir, exist_ok=True)
    if glob.glob(os.path.join(a.results, 'cmp_block_*.npz')):
        df, jdf, pdf_ = load(a.results)
        df.to_csv(os.path.join(a.results, 'QTEG_JEL_v11_compare_summary.csv'), index=False)
        jdf.to_csv(os.path.join(a.results, 'QTEG_JEL_v11_compare_joint.csv'), index=False)
        pdf_.to_csv(os.path.join(a.results, 'QTEG_JEL_v11_compare_paired.csv'), index=False)
    else:                                   # rebuild tables and figures from the summary CSVs
        rd = lambda f: pd.read_csv(os.path.join(a.results, f), keep_default_na=False, na_values=[''])
        df, jdf = rd('QTEG_JEL_v11_compare_summary.csv'), rd('QTEG_JEL_v11_compare_joint.csv')
        if df.empty:
            raise SystemExit(f'no cmp_block_*.npz files or summary CSVs in {a.results}')
    main_table(df, jdf, os.path.join(tabdir, 'tab_compare_main.tex'))
    supp_table(df, jdf, os.path.join(tabdir, 'tab_compare_supp.tex'))
    fig_grid(df, [('a', r'$\alpha$'), ('b', r'$\beta$')], PAR_FIG, figdir, 'paper_fig3_compare_par')
    fig_grid(df, [('s90', r'$S(t_0)=0.9$'), ('s10', r'$S(t_0)=0.1$')], SURV_FIG, figdir, 'paper_fig4_compare_surv')
    print(f'{len(df)} rows; blocks: {df.groupby(["scenario", "n"]).ngroups}; '
          f'max paired SE vs reference {df.se_diff_ref.max():.2f} points')
    print('wrote summary/joint/paired CSVs, tables/tab_compare_main.tex, tables/tab_compare_supp.tex, '
          'figures/paper_fig3_compare_par, figures/paper_fig4_compare_surv')
