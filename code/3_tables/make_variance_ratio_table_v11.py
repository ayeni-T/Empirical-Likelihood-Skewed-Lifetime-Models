"""Variance-ratio table (main text, Section 8.3).

Reads <results_dir>/QTEG_JEL_v11_variance_ratio.csv (written by
code/2_misspecification_and_comparators/QTEG_JEL_variance_ratio_v11.py)
and writes <out_dir>/tab_variance_ratio.tex.

Usage:  python make_variance_ratio_table_v11.py <results_dir> <out_dir>"""
import os, sys
import pandas as pd

R, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
d = pd.read_csv(os.path.join(R, 'QTEG_JEL_v11_variance_ratio.csv'))
TG = [('a', r'$\alpha$'), ('b', r'$\beta$'), ('s90', r'$S(t_0)=0.9$'), ('s10', r'$S(t_0)=0.1$')]

L = [r'\begin{table}[!htb]', r'\centering',
     r'\caption{Variance ratio $r=\sigma_{\mathrm{mod}}/\sigma_\tau$ at the pseudo-true value for the misspecified designs, '
     r'the limiting coverage $2\Phi(1.96\,r)-1$ (\%) of NA implied by~\eqref{eq:na_misspec}, which is also the limit of VCJEL '
     r'when $0.3\le r\le1$, and the simulated coverage of 95\% NA intervals at $n=200$ ($N=5{,}000$). '
     r'$r$ is computed from $4\times10^6$ draws of each design; its Monte Carlo standard error is at most about 0.002. '
     r'For $S(t_0)$, $r$ is the same on the probability and log--log scales.}',
     r'\label{tab:variance_ratio}',
     r'\small\setlength{\tabcolsep}{5pt}',
     r'\begin{tabular}{l ' + ' '.join(['rrr'] * 4) + '}', r'\toprule',
     ' & ' + ' & '.join(r'\multicolumn{3}{c}{%s}' % lab for _, lab in TG) + r' \\',
     ''.join(r'\cmidrule(lr){%d-%d}' % (2 + 3 * k, 4 + 3 * k) for k in range(4)),
     'Sc. & ' + ' & '.join([r'$r$ & Limit & $n{=}200$'] * 4) + r' \\', r'\midrule']
for sc in sorted(d.scenario.unique()):
    cells = []
    for key, _ in TG:
        x = d[(d.scenario == sc) & (d.target == key)].iloc[0]
        cells += ['%.2f' % x.r, '%.1f' % x.na_limit, '%.1f' % x.na_cp_n200]
    L.append('%d & ' % sc + ' & '.join(cells) + r' \\')
L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
open(os.path.join(OUT, 'tab_variance_ratio.tex'), 'w').write('\n'.join(L) + '\n')
print('wrote', os.path.join(OUT, 'tab_variance_ratio.tex'))
