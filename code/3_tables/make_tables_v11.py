"""Generate every LaTeX table of the manuscript from the v9 + v10 ARCTIC output.
Run:  python make_tables_v11.py <results_dir> <out_dir>
v10: rows of the misspecified designs (Sc. 6, 7) are taken from QTEG_JEL_v10_results.csv,
which reproduces v9 and adds the coverage of the actual population survival (_pop columns),
and the new misspecified designs Sc. 10-11 are added from the same file.
Inputs: QTEG_JEL_v9_results.csv, QTEG_JEL_v9_timing.csv, QTEG_JEL_v9_realdata.json,
        QTEG_JEL_v9_block_cpu.csv and (optional) QTEG_JEL_v9_sens_ll.csv
v9 changes: survival tables use the tail-matched log-log (LL) intervals, lengths for
S(t0) are reported relative to NA, joint-region areas carry Monte Carlo SEs, new
tables for survival pseudo-value skewness, LL sensitivity and real-data tail points.
"""
import sys, os, json
import numpy as np, pandas as pd
import warnings; warnings.filterwarnings('ignore')

R, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
df = pd.read_csv(os.path.join(R, 'QTEG_JEL_v9_results.csv')).copy()
f10 = os.path.join(R, 'QTEG_JEL_v10_results.csv')
if os.path.exists(f10):
    d10 = pd.read_csv(f10)
    df = pd.concat([df[~df.scenario.isin(d10.scenario.unique())], d10], ignore_index=True, sort=False)
    df = df.sort_values(['scenario', 'nominal', 'n']).reset_index(drop=True)
else:
    print('NOTE: QTEG_JEL_v10_results.csv not found; using v9 only')
tim = pd.read_csv(os.path.join(R, 'QTEG_JEL_v9_timing.csv'))
rd = json.load(open(os.path.join(R, 'QTEG_JEL_v9_realdata.json')))
r95 = df[np.isclose(df.nominal, 0.95)]

NAME = {'na': 'NA', 'logna': 'log-NA', 'sw': 'SW', 'logsw': 'log-SW', 'jel': 'JEL', 'bajel': 'BAJEL',
        'logjel': 'log-JEL', 'logbajel': 'log-BAJEL', 'vcjel': 'VCJEL',
        'logitjel': 'logit-JEL', 'logitbajel': 'logit-BAJEL',
        'lljel': 'LL-JEL', 'llbajel': 'LL-BAJEL', 'llvcjel': 'LL-VCJEL', 'llvcbajel': 'LL-VCBAJEL'}
PAR7 = ['na', 'logna', 'sw', 'jel', 'bajel', 'logbajel', 'vcjel']
PAR9 = ['na', 'logna', 'sw', 'logsw', 'jel', 'bajel', 'logjel', 'logbajel', 'vcjel']
SUR7 = ['na', 'sw', 'jel', 'bajel', 'logitbajel', 'llbajel', 'llvcjel', 'llvcbajel']
SUR11 = ['na', 'sw', 'jel', 'bajel', 'vcjel', 'logitjel', 'logitbajel', 'lljel', 'llbajel', 'llvcjel', 'llvcbajel']
JM = ['na', 'sw', 'jel', 'bajel', 'logbajel']
CORRECT = [1, 2, 3, 4, 5, 8, 9]
ALLSC = sorted(int(x) for x in df.scenario.unique())
MISSPEC = [s for s in (6, 7, 10, 11) if s in ALLSC]
EXTRA = [s for s in ALLSC if s >= 4]
MCSE = r" The Monte Carlo standard error of a coverage near 95\% is about 0.3 percentage points."
LEVELS = [('s90', '0.9'), ('s', '0.5'), ('s10', '0.1')]
SC_TAG = {s: (f"{s}$^\\dagger$" if s in (6, 7, 10, 11) else f"{s}") for s in range(1, 12)}

def lambda_float(t):
    return t.replace(r'\begin{table}[H]', r'\begin{table}[!htb]', 1)

def w(name, s):
    open(os.path.join(OUT, name), 'w').write(s); print('wrote', name)

def table(label, caption, colspec, head, body, size=r'\footnotesize', sep='3pt', stretch=None, resize=False):
    pre = size + r'\setlength{\tabcolsep}{' + sep + '}' + (r'\renewcommand{\arraystretch}{%s}' % stretch if stretch else '')
    tab = r"\begin{tabular}{" + colspec + "}\n\\toprule\n" + head + body + "\\bottomrule\n\\end{tabular}"
    if resize: tab = r"\resizebox{\linewidth}{!}{%" + "\n" + tab + "}"
    return (r"\begin{table}[H]" "\n\\centering\n" r"\caption{" + caption + "}\n" r"\label{" + label + "}\n"
            + pre + "\n" + tab + "\n\\end{table}\n")

def mhead(methods, lead, sub=('CP', 'AL')):
    k = len(lead); g = len(sub)
    h = ' & '.join(lead) + ' & ' + ' & '.join(r'\multicolumn{%d}{c}{%s}' % (g, NAME[m]) for m in methods) + r' \\' + '\n'
    h += ''.join(r'\cmidrule(lr){%d-%d}' % (k+1+g*i, k+g+g*i) for i in range(len(methods))) + '\n'
    h += ' & '.join(['']*k) + ' & ' + ' & '.join([' & '.join(sub)]*len(methods)) + r' \\' + '\n\\midrule\n'
    return h

def blockrows(d, scen, ns, cellfn, lead_extra=None):
    out = []
    for sc in scen:
        rows = []
        for n in ns:
            r = d[(d.scenario == sc) & (d.n == n)].iloc[0]
            rows.append(f" & {n} & " + ' & '.join(cellfn(r)) + r' \\')
        rows[0] = r'\multirow{%d}{*}{%s}' % (len(rows), SC_TAG[sc]) + rows[0]
        out.append('\n'.join(rows))
    return '\n\\midrule\n'.join(out) + '\n'

NS = sorted(df.n.unique())

def rl(r, m, k):
    """Average length relative to NA for S(t0); NA itself shows its absolute length."""
    return f"{r[f'al_na_{k}']:.3f}" if m == 'na' else f"{r[f'al_{m}_{k}']/r[f'al_na_{k}']:.2f}"

# ── Table: mechanism (Section 4) ─────────────────────────────────────
rows = []
for sc, a in ((1, '1.5'), (3, '3.0')):
    for n in (15, 30, 100):
        r = r95[(r95.scenario == sc) & (r95.n == n)].iloc[0]
        rows.append(f"{a} & {n} & {r.skew_est_a:.2f} & {r.skew_estlog_a:.2f} & {r.mean_kurt_pv_a:.1f} & "
                    f"{r.pct_tlo_a:.1f}\\% & {r.pct_thi_a:.1f}\\% & {r.pct_tlo_log_a:.1f}\\% & {r.pct_thi_log_a:.1f}\\%" + r' \\')
head = (r" & & \multicolumn{2}{c}{Skewness} & Kurtosis & \multicolumn{2}{c}{$T$, original} & \multicolumn{2}{c}{$T$, log} \\" "\n"
        r"\cmidrule(lr){3-4}\cmidrule(lr){6-7}\cmidrule(lr){8-9}" "\n"
        r"$\alpha$ & $n$ & $\hat\alpha$ & $\log\hat\alpha$ & of $\tilde V_i^{(\alpha)}$ & $<-1.96$ & $>1.96$ & $<-1.96$ & $>1.96$ \\" "\n\\midrule\n")
w('tab_mechanism.tex', table('tab:mechanism',
  r"Skewness of $\hat\alpha$ and $\log\hat\alpha$, average sample kurtosis of the $\alpha$ pseudo-values, and one-sided "
  r"tail probabilities of $T=\sqrt n(\bar V-\theta_0)/\hat\sigma_V$ (each nominally $2.5\%$); $N=5{,}000$.",
  'cc cc c cc cc', head, '\n'.join(rows) + '\n', sep='5pt'))

# ── Table: n(1 - rho_n) (Section 7.3) ────────────────────────────────
rows = []
for sc in (1, 2, 3):
    d = r95[r95.scenario == sc].sort_values('n')
    rows.append(f"{sc} & " + ' & '.join(f"{v:.2f}" for v in d.mean_n1mrho_s) + r' \\')
d = r95[r95.scenario.isin([1, 2, 3])].groupby('n').mean_rho_s.mean()
rows.append(r"\midrule" "\n" r"$\bar\rho_n$ & " + ' & '.join(f"{v:.3f}" for v in d) + r' \\')
for k_, S in LEVELS:
    d = r95[r95.scenario.isin([1, 2, 3])].groupby('n')[f'mean_rho_ll_{k_}'].mean()
    rows.append(r"$\bar\rho_n$, log--log, $S(t_0)=%s$ & " % S + ' & '.join(f"{v:.3f}" for v in d) + r' \\')
for p_, lab_ in (('a', r'\alpha'), ('b', r'\beta')):
    d = r95[r95.scenario.isin([1, 2, 3])].groupby('n')[f'mean_rho_{p_}'].mean()
    rows.append(r"$\bar\rho_n$, $%s$ & " % lab_ + ' & '.join(f"{v:.3f}" for v in d) + r' \\')
w('tab_rho.tex', table('tab:rho_rate', r"$n(1-\rho_n)$ for VCJEL on $S(t_0)=0.5$, averaged over $N=5{,}000$ replications, "
  r"and $\bar\rho_n$ averaged over Sc.~1--3, for VCJEL on the probability scale at $S(t_0)=0.5$ "
  r"and on the log--log scale at the three time points, and for VCJEL on $\alpha$ and $\beta$.", 'l' + 'c'*len(NS),
  "Scenario & " + ' & '.join(f"$n={n}$" for n in NS) + r" \\" "\n\\midrule\n", '\n'.join(rows) + '\n',
  size=r'\small', sep='6pt'))

# ── Tables: alpha, beta, Sc. 1-3 ─────────────────────────────────────
for p, lab, label in (('a', r'\alpha', 'tab:sim_alpha'), ('b', r'\beta', 'tab:sim_beta')):
    body = blockrows(r95, [1, 2, 3], NS, lambda r: sum(([f"{r[f'cp_{m}_{p}']:.1f}", f"{r[f'al_{m}_{p}']:.3f}"] for m in PAR7), []))
    w(f'tab_sim_{p}.tex', table(label, r"Coverage probability (CP, \%) and average length (AL) of 95\% intervals for $" + lab +
      r"$, Sc.~1--3, $N=5{,}000$.", 'll ' + ' '.join(['rr']*len(PAR7)), mhead(PAR7, ['Sc.', '$n$']), body,
      size=r'\scriptsize', sep='2.6pt'))

# ── Table: survival, averaged over Sc. 1-3 (CP and length relative to NA) ──
g = r95[r95.scenario.isin([1, 2, 3])].groupby('n').mean(numeric_only=True)
g['n'] = g.index
out = []
for k, S in LEVELS:
    rows = [f" & {n} & " + ' & '.join(f"{g.loc[n, f'cp_{m}_{k}']:.1f} & {rl(g.loc[n], m, k)}" for m in SUR7) + r' \\'
            for n in NS]
    rows[0] = r'\multirow{%d}{*}{%s}' % (len(rows), S) + rows[0]
    out.append('\n'.join(rows))
w('tab_sim_s.tex', table('tab:sim_surv', r"CP (\%) and length of 95\% intervals for $S(t_0)$ at $S(t_0)=0.9$, $0.5$ and $0.1$, "
  r"averaged over Sc.~1--3, $N=5{,}000$. AL is the average length for NA and the average length relative to NA "
  r"(RL) for the other intervals." + MCSE, 'll ' + ' '.join(['cc']*len(SUR7)),
  mhead(SUR7, ['$S(t_0)$', '$n$'], sub=('CP', 'AL')).replace(' & '.join(['CP & AL']*len(SUR7)), 'CP & AL & ' + ' & '.join(['CP & RL']*(len(SUR7)-1))),
  '\n\\midrule\n'.join(out) + '\n', size=r'\scriptsize', sep='2.4pt'))

nz = lambda v: f"{0.0 if abs(v) < 0.005 else v:.2f}"   # no negative zero
# ── Table: skewness of the survival pseudo-values on three scales (Section 7) ──
rows = []
for k_, S in LEVELS:
    blk = []
    for n in (15, 30, 100):
        r = r95[r95.scenario.isin([1, 2, 3]) & (r95.n == n)].mean(numeric_only=True)
        blk.append(f" & {n} & {nz(r[f'mean_skew_pv_{k_}'])} & {nz(r[f'mean_skew_pvlogit_{k_}'])} & {nz(r[f'mean_skew_pvll_{k_}'])} & "
                   f"{r[f'mean_kurt_pv_{k_}']:.1f} & {r[f'mean_kurt_pvll_{k_}']:.1f} & {r[f'mean_rho_{k_}']:.3f} & {r[f'mean_rho_ll_{k_}']:.3f}" + r' \\')
    blk[0] = r'\multirow{3}{*}{%s}' % S + blk[0]; rows.append('\n'.join(blk))
head = (r" & & \multicolumn{3}{c}{Skewness} & \multicolumn{2}{c}{Kurtosis} & \multicolumn{2}{c}{$\bar\rho_n$} \\" "\n"
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}" "\n"
        r"$S(t_0)$ & $n$ & $\psi$ & logit & log--log & $\psi$ & log--log & $\psi$ & log--log \\" "\n\\midrule\n")
w('tab_surv_skew.tex', table('tab:surv_skew', r"Average sample skewness and kurtosis of the survival pseudo-values on the probability "
  r"($\psi$), logit and tail-matched log--log scales, and the average VCJEL calibration factor on the probability and "
  r"log--log scales; Sc.~1--3, $N=5{,}000$.", 'cc ccc cc cc', head, '\n\\midrule\n'.join(rows) + '\n', size=r'\footnotesize', sep='4pt'))

# ── Table: Sc. 4-9, alpha and beta CP, n in {15, 30, 100, 200} ───────
NSUB = [15, 30, 100, 200]
body = blockrows(r95, EXTRA, NSUB,
                 lambda r: [f"{r[f'cp_{m}_a']:.1f}" for m in PAR7] + [f"{r[f'cp_{m}_b']:.1f}" for m in PAR7])
k = len(PAR7)
head = (r" & & \multicolumn{%d}{c}{$\alpha$} & \multicolumn{%d}{c}{$\beta$} \\" % (k, k) + "\n"
        + r"\cmidrule(lr){3-%d}\cmidrule(lr){%d-%d}" % (2+k, 3+k, 2+2*k) + "\n"
        + "Sc. & $n$ & " + ' & '.join(NAME[m] for m in PAR7) + ' & ' + ' & '.join(NAME[m] for m in PAR7) + r" \\" "\n\\midrule\n")
w('tab_sim_extra.tex', lambda_float(table('tab:sim_extra', r"CP (\%) of 95\% intervals for $\alpha$ and $\beta$, Sc.~4--" + str(max(EXTRA)) + r", $N=5{,}000$; "
  r"$^\dagger$misspecified design." + MCSE, 'll ' + 'r'*k + ' ' + 'r'*k, head, body, size=r'\scriptsize', sep='2.4pt', resize=True)))

# ── Table: survival under misspecification, Sc. 6-7 (CP and relative length) ──
blocks = []
TAILS = [('s90', '0.9'), ('s10', '0.1')]
for sc in MISSPEC:
    rows = []
    for k_, S in TAILS:
        for i, n in enumerate(NSUB):
            r = r95[(r95.scenario == sc) & (r95.n == n)].iloc[0]
            rows.append(f" & {S if i == 0 else ''} & {n} & " + ' & '.join(f"{r[f'cp_{m}_{k_}']:.1f} & {rl(r, m, k_)}" for m in SUR7) + r' \\')
    rows[0] = r'\multirow{%d}{*}{%s}' % (len(rows), SC_TAG[sc]) + rows[0]
    blocks.append('\n'.join(rows))
head = mhead(SUR7, ['Sc.', '$S(t_0)$', '$n$']).replace(' & '.join(['CP & AL']*len(SUR7)), 'CP & AL & ' + ' & '.join(['CP & RL']*(len(SUR7)-1)))
w('tab_sim_misspec_surv.tex', lambda_float(table('tab:sim_misspec_surv', r"CP (\%) and length of 95\% intervals for $S(t_0)$ in the "
  r"misspecified designs at $S(t_0)=0.9$ and $0.1$; $t_0$ is the quantile of the pseudo-true QTEG distribution and the "
  r"target is the model-implied survival probability $S_Y(t_0;\thetavec^*)$. AL is the average length for NA and "
  r"RL the average length relative to NA for the other intervals." + MCSE, 'lll ' + ' '.join(['cc']*len(SUR7)), head,
  '\n\\midrule\n'.join(blocks) + '\n', size=r'\scriptsize', sep='2.2pt', resize=True)))

# ── Table: sensitivity to s and the VCJEL floor ──────────────────────
c = r95[r95.scenario.isin(CORRECT)].groupby('n').mean(numeric_only=True)
mx = r95.groupby('n').max(numeric_only=True)
rows = []
for n in NS:
    al = (r95[(r95.n == n) & r95.scenario.isin(CORRECT)].al_logbajel_s25_a /
          r95[(r95.n == n) & r95.scenario.isin(CORRECT)].al_logbajel_s15_a).mean()
    rows.append(f"{n} & {c.loc[n,'cp_bajel_s15_a']:.1f} & {c.loc[n,'cp_bajel_a']:.1f} & {c.loc[n,'cp_bajel_s25_a']:.1f} & "
                f"{c.loc[n,'cp_logbajel_s15_a']:.1f} & {c.loc[n,'cp_logbajel_a']:.1f} & {c.loc[n,'cp_logbajel_s25_a']:.1f} & {al:.2f} & "
                f"{mx.loc[n,'pct_floorhit_03_a']:.1f} & {mx.loc[n,'pct_floorhit_03_s']:.1f} & "
                f"{c.loc[n,'cp_vcjel_f01_a']:.1f} & {c.loc[n,'cp_vcjel_a']:.1f} & {c.loc[n,'cp_vcjel_f05_a']:.1f}" + r' \\')
head = (r" & \multicolumn{3}{c}{BAJEL, $s=$} & \multicolumn{3}{c}{log-BAJEL, $s=$} & AL ratio & \multicolumn{2}{c}{Floor binds (\%)} & \multicolumn{3}{c}{VCJEL, floor $=$} \\" "\n"
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){9-10}\cmidrule(lr){11-13}" "\n"
        r"$n$ & 1.5 & 1.9 & 2.5 & 1.5 & 1.9 & 2.5 & $2.5/1.5$ & $\alpha$ & $S(t_0)$ & 0.1 & 0.3 & 0.5 \\" "\n\\midrule\n")
w('tab_sens.tex', table('tab:sens', r"Sensitivity to the tuning constants at the 95\% level: CP (\%) for $\alpha$ averaged over the "
  r"correctly specified designs, the log-BAJEL length ratio for $s=2.5$ against $s=1.5$, and the largest percentage of samples "
  r"over all designs in which the VCJEL floor $0.3$ binds.", 'c ccc ccc c cc ccc', head, '\n'.join(rows) + '\n',
  size=r'\scriptsize', sep='3.2pt'))

# ── Table: sensitivity of the log-log survival intervals (separate ARCTIC run) ──
fs = os.path.join(R, 'QTEG_JEL_v9_sens_ll.csv')
if os.path.exists(fs):
    sl = pd.read_csv(fs); sl = sl[sl.scenario.isin(CORRECT)]
    rows = []
    for lvl, ks, lab in (('tails', ('s90', 's10'), r'0.9, 0.1'), ('median', ('s',), r'0.5')):
        blk = []
        for n in NS:
            q = sl[sl.n == n]; cp = lambda m: np.mean([q[f'cp_{m}_{k_}'].mean() for k_ in ks])
            alr = np.mean([(q[f'al_llbajel_s25_{k_}']/q[f'al_llbajel_s15_{k_}']).mean() for k_ in ks])
            fb = max(r95[(r95.n == n)][f'pct_floorhit_03_ll_{k_}'].max() for k_ in ks)
            blk.append(f" & {n} & " + ' & '.join(f"{cp(f'llbajel_{t}'):.1f}" for t in ('s15', 's19', 's25')) + ' & ' +
                       ' & '.join(f"{cp(f'llvcbajel_{t}'):.1f}" for t in ('s15', 's19', 's25')) + f" & {alr:.2f} & " +
                       ' & '.join(f"{cp(f'llvcjel_{t}'):.1f}" for t in ('f01', 'f03', 'f05')) + f" & {fb:.1f}" + r' \\')
        blk[0] = r'\multirow{%d}{*}{%s}' % (len(blk), lab) + blk[0]; rows.append('\n'.join(blk))
    head = (r" & & \multicolumn{3}{c}{LL-BAJEL, $s=$} & \multicolumn{3}{c}{LL-VCBAJEL, $s=$} & RL & \multicolumn{3}{c}{LL-VCJEL, floor $=$} & Floor \\" "\n"
            r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){10-12}" "\n"
            r"$S(t_0)$ & $n$ & 1.5 & 1.9 & 2.5 & 1.5 & 1.9 & 2.5 & $2.5/1.5$ & 0.1 & 0.3 & 0.5 & binds (\%) \\" "\n\\midrule\n")
    w('tab_sens_ll.tex', table('tab:sens_ll', r"Sensitivity of the log--log survival intervals at the 95\% level: CP (\%) averaged "
      r"over the correctly specified designs (and over $S(t_0)=0.9$ and $0.1$ in the upper panel), the LL-BAJEL length ratio "
      r"for $s=2.5$ against $s=1.5$, and the largest percentage of samples over all designs in which the floor $0.3$ binds "
      r"on the log--log scale.", 'cc ccc ccc c ccc c', head, '\n\\midrule\n'.join(rows) + '\n', size=r'\scriptsize', sep='3pt'))
else:
    print('NOTE: QTEG_JEL_v9_sens_ll.csv not found; tab_sens_ll.tex not written')

# ── Table: timing ──────────────────────────────────────────────────
# absolute ms: blocks run on the Intel Xeon Gold 6126 only (block -> CPU from the SLURM logs);
# relative cost: all 54 blocks (ratio within the same replication, processor-free)
cpu = pd.read_csv(os.path.join(R, 'QTEG_JEL_v9_block_cpu.csv'))
timc = tim.merge(cpu[['scenario', 'n', 'cpu']], on=['scenario', 'n'], how='left')
CPU_REF = timc.drop_duplicates(['scenario', 'n']).cpu.value_counts().index[0]   # most common processor
import re as _re
CPU_SHORT = _re.sub(r'\(R\)', '', CPU_REF, flags=_re.I).split(' CPU')[0].split(' @')[0].strip()
CPU_SHORT = ' '.join(w if any(ch.isdigit() for ch in w) else w.capitalize() for w in CPU_SHORT.split())
print('absolute times from blocks on:', CPU_REF)
rows = []
for tg, lab, ab, ms in (('alpha', r'$\alpha$', ['na', 'jel', 'logbajel'], ['jel', 'bajel', 'logbajel', 'vcjel']),
                        ('S(t0)', r'$S(t_0)$', ['na', 'jel', 'llvcbajel'], ['jel', 'logitbajel', 'llbajel', 'llvcbajel'])):
    g = timc[timc.target == tg].groupby('n').median(numeric_only=True)
    ga = timc[(timc.target == tg) & (timc.cpu == CPU_REF)].groupby('n').median(numeric_only=True)
    blk = [f" & {n} & " + ' & '.join((f"{ga.loc[n, f'{m}_ms']:.2f}" if n in ga.index else '--') for m in ab) + ' & ' +
           ' & '.join(f"{g.loc[n, f'{m}_rel_to_na']:.1f}" for m in ms) + r' \\' for n in NS]
    blk[0] = r'\multirow{%d}{*}{%s}' % (len(blk), lab) + blk[0]
    rows.append(blk)
head = (r" & & \multicolumn{3}{c}{Time (ms), %s} & \multicolumn{4}{c}{Cost relative to NA, Sc.~1--9} \\" % CPU_SHORT + "\n"
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-9}" "\n"
        r"Target & $n$ & NA & JEL & log-BAJEL & JEL & BAJEL & log-BAJEL & VCJEL \\" "\n\\midrule\n")
body = ('\n'.join(rows[0]) + "\n\\midrule\n" +
        r" & & NA & JEL & LL-VCBAJEL & JEL & logit-BAJEL & LL-BAJEL & LL-VCBAJEL \\" "\n\\midrule\n" + '\n'.join(rows[1]) + '\n')
w('tab_timing.tex', table('tab:timing', r"Median time per 95\% interval on the " + CPU_SHORT + r" nodes, and median cost of " +
  r"each empirical likelihood interval relative to the normal-approximation (NA) interval in the same replication, over "
  r"Sc.~1--9.", 'll ccc cccc', head, body, size=r'\footnotesize', sep='4pt'))

# ── Real data ────────────────────────────────────────────────────────
DS = [('DS1: Bladder Cancer (n=128)', 'DS1'), ('DS2: Boeing 720 (n=213)', 'DS2'),
      ('DS3: Malignant Melanoma (n=205)', 'DS3'), ('DS4: Guinea Pig Survival (n=72)', 'DS4')]
rows = []
for kk, nm in DS:
    e = rd[kk]
    for par, lab, key, sek in (('alpha', r'$\alpha$', 'ci_alpha', 'se_alpha'), ('beta', r'$\beta$', 'ci_beta', 'se_beta')):
        cis = [e[key][m] for m in PAR7]
        rows.append(f"{nm if par == 'alpha' else ''} & {lab} & {e['fit'][par]:.3f} ({e['fit'][sek]:.3f}) & " +
                    ' & '.join(f"({c_[0]:.2f}, {c_[1]:.2f})" for c_ in cis) + r' \\')
        rows.append(r" & & \textit{width} & " + ' & '.join(f"\\textit{{{c_[1]-c_[0]:.2f}}}" for c_ in cis) + r' \\' +
                    (r'[2pt]' if par == 'alpha' else r' \midrule'))
rows[-1] = rows[-1].replace(r' \midrule', '')
w('tab_real_ab.tex', table('tab:realdata_alpha', r"MLE with standard error (SE) and 95\% confidence intervals for $\alpha$ and "
  r"$\beta$, with widths in italics.", 'l c c ' + 'c'*len(PAR7),
  r"Dataset & & MLE (SE) & " + ' & '.join(NAME[m] for m in PAR7) + r" \\" "\n\\midrule\n", '\n'.join(rows) + '\n',
  size='', sep='3pt', resize=True).replace(r'\label{tab:realdata_alpha}', r'\label{tab:realdata_alpha}\label{tab:realdata_beta}'))

TAIL = {'lower': 'L', 'upper': 'U'}
def surv_rows(levels):
    rows = []
    for kk, nm in DS:
        e = rd[kk]
        for j, (lv, lab) in enumerate(levels):
            s_ = e['survival'][lv]
            rows.append(f"{nm if j == 0 else ''} & {lab(s_)} & {s_['psi_hat']:.3f} & " +
                        ' & '.join(f"({s_[m][0]:.3f}, {s_[m][1]:.3f})" for m in SUR7) +
                        f" & {s_['rho_ll']:.3f} ({TAIL[s_['ll_tail']]})" + r' \\')
            rows.append(r" & & \textit{width} & " + ' & '.join(f"\\textit{{{s_[m][1]-s_[m][0]:.3f}}}" for m in SUR7) +
                        (r' & \\[2pt]' if j < len(levels) - 1 else r' & \\ \midrule'))
    rows[-1] = rows[-1].replace(r' \midrule', '')
    return '\n'.join(rows) + '\n'
hd = lambda first: (first + r" & $\hat\psi$ & " + ' & '.join(NAME[m] for m in SUR7) + r" & $\rho_{\mathrm{LL}}$ (tail) \\" "\n\\midrule\n")
w('tab_real_surv.tex', table('tab:realdata_surv', r"Plug-in estimate $\hat\psi$ and 95\% confidence intervals for $S(t_0)$, "
  r"with widths in italics, the log--log VCJEL calibration factor $\rho_{\mathrm{LL}}$ and the tail used by the log--log "
  r"transform (L: $\log(-\log p)$, U: $\log\{-\log(1-p)\}$).", 'l c c ' + 'c'*len(SUR7) + ' c',
  hd(r"Dataset & $t_0$"), surv_rows([('t0', lambda s_: f"{s_['t0']:g}")]), size='', sep='3pt', resize=True))
w('tab_real_surv_tails.tex', table('tab:realdata_surv_tails', r"95\% confidence intervals for $S(t_0)$ at the fitted "
  r"quantiles $\hat S(t_0)=0.9$ and $0.1$, with widths in italics; columns as in Table~\ref{tab:realdata_surv}.",
  'l c c ' + 'c'*len(SUR7) + ' c', hd(r"Dataset & $t_0$"),
  surv_rows([('fitted_s90', lambda s_: f"{s_['t0']:.3g}"), ('fitted_s10', lambda s_: f"{s_['t0']:.3g}")]),
  size='', sep='3pt', resize=True))

def sci(v):
    m, e_ = f"{v:.1e}".split('e'); return f"${m}\\times10^{{{int(e_)}}}$"
def ci2(c_): return f"({c_[0]:.2f}, {c_[1]:.2f})"
rows = []
for kk, nm in DS:
    e = rd[kk]; dg = e['diagnostics']; dm = e['drop_min']; gf = e['gof']; n = len(e['ci_alpha']) and None
    nobs = int(kk.split('n=')[1].rstrip(')'))
    rows.append(f"{nm} & {dg['min_y']:g} & {sci(dg['p_model_le_min_y'])} & {1/nobs:.3f} & "
                f"{dg['pv_alpha_at_min_y']:.1f} ({dg['pv_alpha_median']:.1f}) & {gf['p_min']:.3f} & {gf['p_ad']:.3f} & "
                f"{e['fit']['alpha']:.2f} & {dg['se_ratio_alpha']:.2f} & {ci2(e['ci_alpha']['jel'])} & {ci2(e['ci_alpha']['na'])} & "
                f"{dm['alpha_hat']:.2f} & {dm['se_ratio_alpha']:.2f} & {dm['gof']['p_min']:.2f} & {dm['gof']['p_ad']:.2f} & {ci2(dm['ci_alpha']['jel'])} & {ci2(dm['ci_alpha']['na'])}" + r' \\')
head = (r" & & & & & \multicolumn{2}{c}{Bootstrap $p$} & \multicolumn{4}{c}{Full data} & \multicolumn{6}{c}{Without $y_{(1)}$, refitted} \\" "\n"
        r"\cmidrule(lr){6-7}\cmidrule(lr){8-11}\cmidrule(lr){12-17}" "\n"
        r"Dataset & $y_{(1)}$ & $\hat F(y_{(1)})$ & $1/n$ & Pseudo-value of $y_{(1)}$ & $U_{\min}$ & $A^2$ & $\hat\alpha$ & SE ratio & JEL & NA & $\hat\alpha$ & SE ratio & $U_{\min}$ $p$ & $A^2$ $p$ & JEL & NA \\" "\n\\midrule\n")
w('tab_real_diag.tex', table('tab:realdata_diag', r"Lower-tail diagnostics, parametric-bootstrap goodness-of-fit $p$-values "
  r"($B=10{,}000$) and 95\% intervals for $\alpha$, with and without $y_{(1)}$; $U_{\min}$ $p$ and $A^2$ $p$ are the bootstrap "
  r"$p$-values of the two tests after deleting $y_{(1)}$.", 'l c c c c cc cc ll cccc ll', head,
  '\n'.join(rows) + '\n', size='', sep='3pt', resize=True))

# ── Appendix table: coverage of the actual population survival P_F(Y > t0) ──
if any(f'cp_na_s10_pop' in df.columns and df.loc[df.scenario == sc, 'cp_na_s10_pop'].notna().any() for sc in MISSPEC):
    rows_ = []
    for sc in MISSPEC:
        blk = []
        for k_, S in [('s90', '0.9'), ('s', '0.5'), ('s10', '0.1')]:
            for i, n in enumerate(NSUB):
                r = r95[(r95.scenario == sc) & (r95.n == n)].iloc[0]
                lead = (f"{S} ({r[f'psi_pop_{k_}']:.3f})" if i == 0 else '')
                blk.append(f" & {lead} & {n} & " + ' & '.join(f"{r[f'cp_{m}_{k_}_pop']:.1f}" for m in SUR7) + r' \\')
        blk[0] = r'\multirow{%d}{*}{%s}' % (len(blk), SC_TAG[sc]) + blk[0]; rows_.append('\n'.join(blk))
    head = ("Sc. & $S_Y(t_0;\\thetavec^*)$ ($P_F$) & $n$ & " + ' & '.join(NAME[m] for m in SUR7) + r" \\" "\n\\midrule\n")
    w('tab_pop_target.tex', table('tab:pop_target', r"CP (\%) of the 95\% intervals for $S(t_0)$ in the misspecified designs, "
      r"evaluated against the actual population survival probability $P_F(Y>t_0)$ (in parentheses) instead of the "
      r"model-implied $S_Y(t_0;\thetavec^*)$; $t_0$ is the quantile of the pseudo-true QTEG distribution, so "
      r"$S_Y(t_0;\thetavec^*)$ equals the stated level." + MCSE, 'llc ' + 'c'*len(SUR7), head,
      '\n\\midrule\n'.join(rows_) + '\n', size=r'\scriptsize', sep='3pt', resize=True)
      .replace(r'\resizebox{\linewidth}{!}', r'\resizebox*{!}{0.78\textheight}'))  # 48 rows: fit to page height

# ── Appendix tables ──────────────────────────────────────────────────
def land(label, caption, colspec, head, body):
    return (r"\begin{table}[H]" "\n\\centering\n" r"\caption{" + caption + "}\n" r"\label{" + label + "}\n"
            r"\fontsize{6.6}{7.8}\selectfont\setlength{\tabcolsep}{2.6pt}\renewcommand{\arraystretch}{0.95}" "\n"
            r"\begin{tabular}{" + colspec + "}\n\\toprule\n" + head + body + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")
GROUPS = ([(ALLSC, r'all designs')] if len(ALLSC) <= 9 else
          [(ALLSC[:6], r'Sc.~1--6'), (ALLSC[6:], r'Sc.~7--%d' % max(ALLSC))])
NAPP = NS   # v11: all six sample sizes in the Supplementary Material
s = ''
for p, lab in (('a', r'\alpha'), ('b', r'\beta')):
    for j, (sc, gl) in enumerate(GROUPS):
        body = blockrows(r95, sc, NAPP, lambda r: sum(([f"{r[f'cp_{m}_{p}']:.1f}", f"{r[f'al_{m}_{p}']:.3f}"] for m in PAR9), []))
        s += land(f'app:tab:{p}{j+1}', r"CP (\%) and AL of 95\% intervals for $" + lab + r"$, " + gl + r", all methods; $^\dagger$misspecified.",
                  'll ' + ' '.join(['rr']*len(PAR9)), mhead(PAR9, ['Sc.', '$n$']), body) + "\\clearpage\n"
k = len(SUR11)
for k_, S in LEVELS:
    head = mhead(SUR11, ['Sc.', '$n$']).replace(' & '.join(['CP & AL']*k), 'CP & AL & ' + ' & '.join(['CP & RL']*(k-1)))
    for j, (sc, gl) in enumerate(GROUPS):
        body = blockrows(r95, sc, NAPP, lambda r: sum(([f"{r[f'cp_{m}_{k_}']:.1f}", rl(r, m, k_)] for m in SUR11), []))
        s += land(f'app:tab:s{k_}_{j+1}', r"CP (\%) and length of 95\% intervals for $S(t_0)$ at $S(t_0)=" + S + r"$, " + gl +
                  r", all methods; AL is the NA average length and RL the length relative to NA; $^\dagger$misspecified.",
                  'll ' + ' '.join(['cc']*k), head, body).replace(r'\setlength{\tabcolsep}{2.6pt}', r'\setlength{\tabcolsep}{1.9pt}') + "\\clearpage\n"
d9 = df[df.scenario.isin([1, 2, 3]) & ~np.isclose(df.nominal, 0.95)].copy()
out = []
for nom in (0.90, 0.99):
    dd = d9[np.isclose(d9.nominal, nom)]
    blk = blockrows(dd, [1, 2, 3], NS, lambda r: [f"{r[f'cp_{m}_a']:.1f}" for m in PAR9] + [f"{r[f'cp_{m}_b']:.1f}" for m in PAR9])
    out.append(r"\multicolumn{%d}{l}{\textit{Nominal level %d\%%}} \\" % (2+2*len(PAR9), int(round(100*nom))) + "\n\\midrule\n" + blk)
k = len(PAR9)
head = (r" & & \multicolumn{%d}{c}{$\alpha$} & \multicolumn{%d}{c}{$\beta$} \\" % (k, k) + "\n"
        + r"\cmidrule(lr){3-%d}\cmidrule(lr){%d-%d}" % (2+k, 3+k, 2+2*k) + "\n"
        + "Sc. & $n$ & " + ' & '.join(NAME[m] for m in PAR9) + ' & ' + ' & '.join(NAME[m] for m in PAR9) + r" \\" "\n\\midrule\n")
s += land('app:tab:nominal', r"CP (\%) at the 90\% and 99\% levels for $\alpha$ and $\beta$, Sc.~1--3.",
          'll ' + 'r'*k + ' ' + 'r'*k, head, '\\midrule\n'.join(out)) + "\\clearpage\n"
head = (r" & & \multicolumn{5}{c}{CP (\%)} & \multicolumn{4}{c}{Area relative to NA} \\" "\n"
        r"\cmidrule(lr){3-7}\cmidrule(lr){8-11}" "\n"
        "Sc. & $n$ & " + ' & '.join(NAME[m] for m in JM) + ' & ' + ' & '.join(NAME[m] for m in JM[1:]) + r" \\" "\n\\midrule\n")
JG = [([1, 2, 3, 4, 5], 'Sc.~1--5'), ([6, 7, 8, 9], 'Sc.~6--9')] if max(ALLSC) <= 9 else \
     [([1, 2, 3, 4, 5, 6], 'Sc.~1--6'), (ALLSC[6:], 'Sc.~7--%d' % max(ALLSC))]
for j, (sc, gl) in enumerate(JG):
    body = blockrows(r95, sc, NS, lambda r: [f"{r[f'cp_{m}_joint']:.1f}" for m in JM] +
                     [f"{r[f'arearatio_{m}_joint']:.2f} ({r[f'arearatio_se_{m}_joint']:.2f})" for m in JM[1:]])
    s += land('tab:sim_joint' if j == 0 else 'tab:sim_joint2', r"Coverage probability and average area (relative to the NA ellipse) of 95\% joint regions for "
              r"$(\alpha,\beta)$, " + gl + r"; areas from all $5{,}000$ replications with Monte Carlo standard errors in parentheses; $^\dagger$misspecified.", 'll rrrrr rrrr', head, body) + ("\\clearpage\n" if j == 0 else "")
w('tab_appendix.tex', '\\begin{landscape}\n' + s + '\\end{landscape}\n')

# ── Main-text joint-region table (compact; full version in the appendix) ──
NJ = [15, 30, 100, 200]
head = (r" & & \multicolumn{5}{c}{CP (\%)} & \multicolumn{4}{c}{Area relative to NA} \\" "\n"
        r"\cmidrule(lr){3-7}\cmidrule(lr){8-11}" "\n"
        "Sc. & $n$ & " + ' & '.join(NAME[m] for m in JM) + ' & ' + ' & '.join(NAME[m] for m in JM[1:]) + r" \\" "\n\\midrule\n")
body = blockrows(r95, [1, 2, 3] + MISSPEC, NJ, lambda r: [f"{r[f'cp_{m}_joint']:.1f}" for m in JM] +
                 [f"{r[f'arearatio_{m}_joint']:.2f}" for m in JM[1:]])
w('tab_joint_main.tex', table('tab:joint_main', r"Coverage probability (CP, \%) and average area relative to the NA ellipse of "
  r"95\% joint regions for $(\alpha,\beta)$, $N=5{,}000$; $^\dagger$misspecified design. The Monte Carlo standard error "
  r"of the area ratio is at most 0.9\% of the ratio for JEL and BAJEL and 4.0\% for log-BAJEL; all designs and sample "
  r"sizes, with standard errors, are given in Tables~\ref{S-tab:sim_joint}--\ref{S-tab:sim_joint2} of the Supplementary Material.",
  'll rrrrr rrrr', head, body, size=r'\footnotesize', sep='4pt'))

# ── Combined (panelled) tables used in the manuscript ────────────────
import re as _re2
def _parts(name):
    t = open(os.path.join(OUT, name)).read()
    cap = t[t.index(r'\caption{') + 9:]
    depth, k = 1, 0
    while depth:
        depth += {'{': 1, '}': -1}.get(cap[k], 0); k += 1
    cap = cap[:k - 1]
    labels = _re2.findall(r'\\label\{[^}]*\}', t)
    body = t[t.rindex(labels[-1]) + len(labels[-1]):t.rindex(r'\end{table}')].strip('\n')
    return cap, labels, body

def combine(name, label, caption, panels, float_spec='!htbp', pre='', scale=None):
    """panels: list of (panel title, source table file)."""
    labs, out = [], []
    for i, (ttl, f) in enumerate(panels):
        _, lb, body = _parts(f)
        if scale: body = body.replace(r'\resizebox{\linewidth}', r'\resizebox{%s\linewidth}' % scale)
        labs += [l for l in lb if l not in labs]
        out.append(r"\par\smallskip\textit{Panel %s: %s}\par\smallskip" % ("ABCDEF"[i], ttl) + "\n{" + body + "}\n")
    labs = [r'\label{%s}' % label] + [l for l in labs if l != r'\label{%s}' % label]
    s = (r"\begin{table}[" + float_spec + "]\n\\centering\n" + pre + "\\caption{" + caption + "}\n" + ''.join(labs) + "\n"
         + "\\medskip\n".join(out) + "\\end{table}\n")
    w(name, s)

combine('tab_diag.tex', 'tab:mechanism',
        r"Diagnostics of the pseudo-values, $N=5{,}000$. Panel A: skewness of $\hat\alpha$ and $\log\hat\alpha$, average "
        r"sample kurtosis of the $\alpha$ pseudo-values and one-sided tail probabilities of "
        r"$T=\sqrt n(\bar V-\theta_0)/\hat\sigma_V$ (each nominally $2.5\%$). Panel B: average sample skewness and kurtosis "
        r"of the survival pseudo-values on the probability ($\psi$), logit and tail-matched log--log scales, and the "
        r"average VCJEL calibration factor on the probability and log--log scales, Sc.~1--3.",
        [(r"$\alpha$, Sc.~1 and 3", 'tab_mechanism.tex'), (r"$S(t_0)$, Sc.~1--3", 'tab_surv_skew.tex')])
combine('tab_sim_ab.tex', 'tab:sim_alpha',
        r"Coverage probability (CP, \%) and average length (AL) of 95\% intervals for $\alpha$ (Panel A) and $\beta$ "
        r"(Panel B), Sc.~1--3, $N=5{,}000$." + MCSE,
        [(r"$\alpha$", 'tab_sim_a.tex'), (r"$\beta$", 'tab_sim_b.tex')], float_spec='p')
combine('tab_real_int.tex', 'tab:realdata_alpha',
        r"Real data: MLE with standard error and 95\% confidence intervals for $\alpha$ and $\beta$ (Panel A), and the "
        r"plug-in estimate $\hat\psi$ and 95\% intervals for $S(t_0)$ at the fixed time $t_0$ (Panel B); widths in "
        r"italics. $\rho_{\mathrm{LL}}$ is the log--log VCJEL calibration factor, and the letter in parentheses "
        r"identifies the log--log branch used (L: $\log(-\log p)$, U: $\log\{-\log(1-p)\}$).",
        [(r"$\alpha$ and $\beta$", 'tab_real_ab.tex'), (r"$S(t_0)$ at the fixed time $t_0$", 'tab_real_surv.tex')], float_spec='p',
        pre=r"\renewcommand{\arraystretch}{0.88}" + "\n")
combine('tab_real_tails_supp.tex', 'tab:realdata_surv_tails',
        r"Real data, descriptive comparison of interval widths at the fitted quantiles: $t_0$ is chosen from the same "
        r"data so that $\hat S(t_0)=0.9$ or $0.1$, so these are not intervals for a fixed-time target. Widths in italics; "
        r"$\rho_{\mathrm{LL}}$ and the branch letter as in Table~\ref{M-tab:realdata_alpha} of the main paper.",
        [(r"fitted quantiles $\hat S(t_0)=0.9$ and $0.1$", 'tab_real_surv_tails.tex')], float_spec='htbp',
        pre=r"\renewcommand{\arraystretch}{0.88}" + "\n")
combine('tab_extra_all.tex', 'tab:sim_extra',
        r"Additional and misspecified designs, 95\% level, $N=5{,}000$; $^\dagger$misspecified design. Panel A: CP (\%) "
        r"for $\alpha$ and $\beta$, Sc.~4--" + str(max(EXTRA)) + r". Panel B: CP (\%) and length of the intervals for "
        r"$S(t_0)$ at $S(t_0)=0.9$ and $0.1$ in the misspecified designs, with $t_0$ the quantile of the pseudo-true QTEG "
        r"distribution and target $S_Y(t_0;\thetavec^*)$; AL is the NA average length and RL the length relative to NA." + MCSE,
        [(r"$\alpha$ and $\beta$, Sc.~4--%d" % max(EXTRA), 'tab_sim_extra.tex'),
         (r"$S(t_0)$, misspecified designs", 'tab_sim_misspec_surv.tex')],
        float_spec='p', pre=r"\renewcommand{\arraystretch}{0.85}" + "\n", scale='0.86')
combine('tab_sens_all.tex', 'tab:sens',
        r"Sensitivity to the tuning constants at the 95\% level. Panel A: CP (\%) for $\alpha$ averaged over the "
        r"correctly specified designs, the log-BAJEL length ratio for $s=2.5$ against $s=1.5$, and the largest "
        r"percentage of samples over all designs in which the VCJEL floor $0.3$ binds. Panel B: the same for the log--log "
        r"survival intervals, averaged over $S(t_0)=0.9$ and $0.1$ (upper block) and at $S(t_0)=0.5$ (lower block).",
        [(r"$\alpha$", 'tab_sens.tex'), (r"log--log survival intervals", 'tab_sens_ll.tex')])

# ── v11: main-text table of the two survival targets (review: move into main results) ──
d = r95[r95.scenario.isin([6, 10])]
rows = []
for sc in (6, 10):
    for k_, S in (('s90', '0.9'), ('s10', '0.1')):
        for i, n in enumerate([15, 30, 100, 200]):
            r = d[(d.scenario == sc) & (d.n == n)].iloc[0]
            lead = (f"{SC_TAG[sc]} & {S} ({r[f'psi_pop_{k_}']:.3f})" if i == 0 else ' & ')
            cells = []
            for m in ('na', 'sw', 'llbajel'):
                cells += [f"{r[f'cp_{m}_{k_}']:.1f}", f"{r[f'cp_{m}_{k_}_pop']:.1f}"]
            rows.append(f"{lead} & {n} & " + ' & '.join(cells) + r" \\")
        rows.append(r"\addlinespace[2pt]")
head = (r"Sc. & $S_Y(t_0;\thetavec^*)$ ($P_F$) & $n$ & \multicolumn{2}{c}{NA} & \multicolumn{2}{c}{SW} & \multicolumn{2}{c}{LL-BAJEL} \\" "\n"
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}" "\n"
        r" & & & Model & Actual & Model & Actual & Model & Actual \\" "\n\\midrule\n")
w('tab_pop_main.tex', table('tab:pop_main', r"Coverage (\%) of 95\% intervals for a survival probability in the lognormal "
  r"(Sc.~6) and generalized gamma (Sc.~10) designs, against the model-implied target $S_Y(t_0;\thetavec^*)$ (Model) and "
  r"the actual probability $P_F(Y>t_0)$ (Actual, value in parentheses). The fixed time $t_0$ is the quantile of the "
  r"pseudo-true QTEG distribution. All methods and the other misspecified designs are in the Supplementary Material.",
  'llc rr rr rr', head, '\n'.join(rows[:-1]) + '\n', size=r'\footnotesize', sep='4pt').replace('[H]', '[!htbp]'))
