"""Interval-score and one-sided miss-rate tables of the QTEG JEL paper (v11).
Reads  results/QTEG_JEL_v11_iscore_summary.csv  (written by merge_iscore_v11.py)
Writes <out_dir>/tab_iscore_main.tex  (main text)  and  <out_dir>/tab_iscore_supp.tex
       (supplement: scores for the parameters and for S(t0), one-sided miss rates).
Scores are reported relative to NA in the same setting; for Sc. 1-3 the three
scenario-level values are averaged.
Usage:  python make_iscore_tables_v11.py <results_dir> <out_dir>"""
import os, sys
import pandas as pd

R, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
d = pd.read_csv(os.path.join(R, 'QTEG_JEL_v11_iscore_summary.csv'))
NAME = {'na': 'NA', 'logna': 'log-NA', 'sw': 'SW', 'jel': 'JEL', 'bajel': 'BAJEL',
        'logbajel': 'log-BAJEL', 'vcjel': 'VCJEL', 'logitbajel': 'logit-BAJEL',
        'llbajel': 'LL-BAJEL', 'llvcbajel': 'LL-VCBAJEL', 'llvcjel': 'LL-VCJEL'}
GROUPS = [('Sc.~1--3', [1, 2, 3])] + [('Sc.~%d' % s, [s]) for s in range(4, 12)]


def val(scs, target, method, n, col='is_ratio_to_na'):
    q = d[d.scenario.isin(scs) & (d.target == target) & (d.method == method) & (d.n == n)]
    return q[col].mean()


def f2(x): return '%.2f' % x
def f1(x): return '%.1f' % x


def main_table():
    cols = [([1, 2, 3], n) for n in (15, 50, 200)] + [([6], n) for n in (15, 50, 200)] + [([10], n) for n in (15, 50, 200)]
    L = [r'\begin{table}[!htbp]', r'\centering',
         r'\caption{Interval score of 95\% intervals relative to NA in the same setting (lower is better; 1 = as good as NA). '
         r'The interval score is the length plus $2/0.05$ times the distance by which the interval misses the target. '
         r'Sc.~1--3 are averaged; in Sc.~6 and~10 the target is the pseudo-true value. For $S(t_0)$, NA and SW are on the '
         r'logit scale. All designs and methods, and the one-sided miss rates, are in the Supplementary Material.}',
         r'\label{tab:iscore}', r'\footnotesize', r'\setlength{\tabcolsep}{4pt}', r'\begin{tabular}{@{}lrrrrrrrrr@{}}',
         r'\toprule',
         r' & \multicolumn{3}{c}{Sc.~1--3} & \multicolumn{3}{c}{Sc.~6} & \multicolumn{3}{c}{Sc.~10}\\',
         r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}',
         r'Method & $n=15$ & $n=50$ & $n=200$ & $n=15$ & $n=50$ & $n=200$ & $n=15$ & $n=50$ & $n=200$\\', r'\midrule']
    for lab, tgt, meths in [(r'A.\ $\alpha$', 'a', ['sw', 'jel', 'bajel', 'logbajel', 'vcjel']),
                            (r'B.\ $\beta$', 'b', ['sw', 'jel', 'bajel', 'logbajel', 'vcjel']),
                            (r'C.\ $S(t_0)$ at $S(t_0)=0.1$', 's10', ['sw', 'logitbajel', 'llbajel', 'llvcbajel'])]:
        L.append(r'\multicolumn{10}{@{}l}{\textit{%s}}\\' % lab)
        for m in meths:
            L.append(NAME[m] + ' & ' + ' & '.join(f2(val(s, tgt, m, n)) for s, n in cols) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(L) + '\n'


def supp_tables():
    out = []
    # parameters
    L = [r'\begin{table}[!htbp]', r'\centering',
         r'\caption{Interval score of 95\% intervals for $\alpha$ and $\beta$ relative to NA in the same setting (lower is '
         r'better), all designs; Sc.~1--3 averaged. Sc.~6, 7, 10 and 11 are misspecified, and their target is the '
         r'pseudo-true value.}', r'\label{tab:iscore_par}', r'\scriptsize', r'\setlength{\tabcolsep}{3.5pt}',
         r'\begin{tabular}{@{}llrrrrrr@{}}', r'\toprule',
         r' & & \multicolumn{3}{c}{$\alpha$} & \multicolumn{3}{c}{$\beta$}\\', r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}',
         r'Design & Method & $n=15$ & $n=50$ & $n=200$ & $n=15$ & $n=50$ & $n=200$\\', r'\midrule']
    for gi, (g, scs) in enumerate(GROUPS):
        if gi: L.append(r'\addlinespace[2pt]')
        for k, m in enumerate(['sw', 'logna', 'jel', 'bajel', 'logbajel', 'vcjel']):
            L.append((g if k == 0 else '') + ' & ' + NAME[m] + ' & ' +
                     ' & '.join(f2(val(scs, t, m, n)) for t in ('a', 'b') for n in (15, 50, 200)) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    out.append('\n'.join(L))
    # survival
    L = [r'\begin{table}[!htbp]', r'\centering',
         r'\caption{Interval score of 95\% intervals for $S(t_0)$ relative to the logit Wald interval (NA) in the same '
         r'setting (lower is better), all designs; Sc.~1--3 averaged.}', r'\label{tab:iscore_surv}', r'\scriptsize',
         r'\setlength{\tabcolsep}{3.5pt}', r'\begin{tabular}{@{}llrrrrrrrrr@{}}', r'\toprule',
         r' & & \multicolumn{3}{c}{$S(t_0)=0.9$} & \multicolumn{3}{c}{$S(t_0)=0.5$} & \multicolumn{3}{c}{$S(t_0)=0.1$}\\',
         r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}',
         r'Design & Method & $n=15$ & $n=50$ & $n=200$ & $n=15$ & $n=50$ & $n=200$ & $n=15$ & $n=50$ & $n=200$\\', r'\midrule']
    for gi, (g, scs) in enumerate(GROUPS):
        if gi: L.append(r'\addlinespace[2pt]')
        for k, m in enumerate(['sw', 'logitbajel', 'llbajel', 'llvcbajel', 'llvcjel']):
            L.append((g if k == 0 else '') + ' & ' + NAME[m] + ' & ' +
                     ' & '.join(f2(val(scs, t, m, n)) for t in ('s90', 's', 's10') for n in (15, 50, 200)) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    out.append('\n'.join(L))
    # one-sided misses
    L = [r'\begin{table}[!htbp]', r'\centering',
         r"\caption{One-sided miss rates (\%) of 95\% intervals: ``low'' is the percentage of samples in which the target "
         r"lies below the interval and ``high'' the percentage in which it lies above it. Each is 2.5\% for an exact, "
         r'equal-tailed interval. Sc.~1--3 averaged.}',
         r'\label{tab:miss}', r'\scriptsize', r'\setlength{\tabcolsep}{3.5pt}', r'\begin{tabular}{@{}llrrrrrrrrrrrr@{}}',
         r'\toprule',
         r' & & \multicolumn{4}{c}{$\alpha$} & \multicolumn{4}{c}{$\beta$} & \multicolumn{4}{c}{$S(t_0)=0.1$}\\',
         r'\cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(lr){11-14}',
         r' & & \multicolumn{2}{c}{$n=15$} & \multicolumn{2}{c}{$n=200$} & \multicolumn{2}{c}{$n=15$} & \multicolumn{2}{c}{$n=200$} & \multicolumn{2}{c}{$n=15$} & \multicolumn{2}{c}{$n=200$}\\',
         r'Design & Method & low & high & low & high & low & high & low & high & low & high & low & high\\', r'\midrule']
    pairs = [('NA', 'na', 'na'), ('SW', 'sw', 'sw'), ('JEL / LL-JEL', 'jel', 'lljel'),
             ('log-BAJEL / LL-BAJEL', 'logbajel', 'llbajel'), ('VCJEL / LL-VCBAJEL', 'vcjel', 'llvcbajel')]
    for gi, (g, scs) in enumerate([('Sc.~1--3', [1, 2, 3]), ('Sc.~6', [6]), ('Sc.~7', [7]), ('Sc.~10', [10]), ('Sc.~11', [11])]):
        if gi: L.append(r'\addlinespace[2pt]')
        for k, (lab, mp, ms) in enumerate(pairs):
            cells = []
            for t, m in (('a', mp), ('b', mp), ('s10', ms)):
                for n in (15, 200):
                    cells += [f1(val(scs, t, m, n, 'miss_low')), f1(val(scs, t, m, n, 'miss_high'))]
            L.append((g if k == 0 else '') + ' & ' + lab + ' & ' + ' & '.join(cells) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    out.append('\n'.join(L))
    return '\n\n'.join(out) + '\n'


with open(os.path.join(OUT, 'tab_iscore_main.tex'), 'w') as fh:
    fh.write(main_table())
with open(os.path.join(OUT, 'tab_iscore_supp.tex'), 'w') as fh:
    fh.write(supp_tables())
print('wrote', os.path.join(OUT, 'tab_iscore_main.tex'), 'and tab_iscore_supp.tex')
