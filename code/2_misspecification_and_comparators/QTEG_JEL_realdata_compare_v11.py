#!/usr/bin/env python3
"""
QTEG_JEL_realdata_compare_v11.py  --  comparator intervals for the four real datasets

For each dataset (complete data) and the fixed times t0 of the paper (Table 9, Panel B):
  * 95% intervals for alpha and beta: NA, log-BAJEL, profile LR, profile EL, BA profile EL,
    parametric and nonparametric BCa bootstrap (B = 9,999);
  * 95% intervals for the model-implied S_Y(t0; theta): logit Wald, LL-BAJEL, LL-VCBAJEL,
    Wald cloglog, profile LR, profile EL, BCa bootstraps;
  * a model-free reference for the actual survival probability P(Y > t0): the empirical
    proportion of observations exceeding t0 with its Clopper-Pearson interval.
Writes results/QTEG_JEL_v11_realdata_compare.csv and tables/tab_realdata_compare.tex.

Usage:  python QTEG_JEL_realdata_compare_v11.py [--B 9999]
"""
import os, argparse
import numpy as np, pandas as pd
from scipy.stats import beta as beta_dist, chi2
import QTEG_JEL_Arctic_v10 as Q
import QTEG_JEL_compare_v11 as C

BASE = os.path.dirname(os.path.abspath(__file__))
T0 = {'DS1': 4.0, 'DS2': 50.0, 'DS3': 1.5, 'DS4': 1.5}     # Section 9.1 of the paper


def clopper_pearson(k, n, nominal=0.95):
    a = 1 - nominal
    lo = 0.0 if k == 0 else beta_dist.ppf(a/2, k, n - k + 1)
    hi = 1.0 if k == n else beta_dist.ppf(1 - a/2, k + 1, n - k)
    return lo, hi


def run(B, seed=20261205):
    rows = []
    cut1 = chi2.ppf(0.95, 1)
    for name, y in Q.DATASETS.items():
        ds = name.split(':')[0]; y = np.asarray(y, float); n = len(y)
        fit = Q.qteg_mle(y); pv = Q.compute_pseudovalues(y, fit); P = C.make_profiles(y, fit)
        rng = np.random.default_rng([seed, n])
        x = P['x']; ah, bh = fit['alpha'], fit['beta']
        boot = {'pb': C.boot_fits(rng.gamma(ah, 1/bh, size=(B, n))),
                'npb': C.boot_fits(x[rng.integers(0, n, size=(B, n))])}
        def add(target, method, ci, est):
            rows.append(dict(dataset=ds, n=n, target=target, method=method, est=est,
                             lo=float(min(ci)), hi=float(max(ci)), length=float(abs(ci[1] - ci[0]))))
        for p, j in (('alpha', 0), ('beta', 1)):
            th = ah if j == 0 else bh; se = np.sqrt(fit['cov'][j, j])
            VL = pv['pv_la'] if j == 0 else pv['pv_lb']; loo = pv['loo_alpha'] if j == 0 else pv['loo_beta']
            add(p, 'NA (Wald)', Q.wald(th, se, 0.95), th)
            add(p, 'log-BAJEL', tuple(np.exp(Q.el_ci(Q.bajel_ratio, VL, 0.95))), th)
            plr = P['plr_a'] if j == 0 else P['plr_b']; pel = P['pel_a'] if j == 0 else P['pel_b']
            add(p, 'Profile LR', tuple(np.exp(C.invert(plr, np.log(th), cut1))), th)
            add(p, 'Profile EL', tuple(np.exp(C.invert(lambda u: pel(u, False), np.log(th), cut1))), th)
            add(p, 'BA profile EL', tuple(np.exp(C.invert(lambda u: pel(u, True), np.log(th), cut1))), th)
            for tag, lab in (('pb', 'PB BCa'), ('npb', 'NPB BCa')):
                add(p, lab, C.bca(boot[tag][j], th, loo), th)
        t0 = T0[ds]
        sv = Q.surv_pseudovalues(pv, t0); psi = sv['psi']
        cis, _, var_m = Q.surv_intervals(fit, pv, sv, t0, 0.95); cis.pop('_rho_ll', None)
        tgt = f'S({t0:g})'
        add(tgt, 'NA (logit)', cis['na'], psi); add(tgt, 'LL-BAJEL', cis['llbajel'], psi)
        add(tgt, 'LL-VCBAJEL', cis['llvcbajel'], psi)
        se = np.sqrt(var_m); u = np.log(-np.log(psi)); su = se/abs(psi*np.log(psi))
        add(tgt, 'Wald cloglog', tuple(sorted(np.exp(-np.exp([u - 1.96*su, u + 1.96*su])))), psi)
        lg = lambda q: np.log(q/(1 - q)); ex = lambda v: 1/(1 + np.exp(-np.asarray(v)))
        f_plr = P['plr_s'](t0); f_pel = P['pel_s'](t0, False)
        add(tgt, 'Profile LR', tuple(ex(C.invert(lambda v: f_plr(ex(v)), lg(psi), cut1))), psi)
        add(tgt, 'Profile EL', tuple(ex(C.invert(lambda v: f_pel(ex(v)), lg(psi), cut1))), psi)
        loo_s = Q.qteg_sf(t0, pv['loo_alpha'], pv['loo_beta'])
        for tag, lab in (('pb', 'PB BCa'), ('npb', 'NPB BCa')):
            sb = Q.qteg_sf(t0, boot[tag][0], boot[tag][1]); add(tgt, lab, C.bca(sb, psi, loo_s), psi)
        k = int(np.sum(y > t0))
        add(tgt, 'Empirical (Clopper-Pearson)', clopper_pearson(k, n), k/n)
        print(f'{ds}: done (t0 = {t0:g}, empirical P(Y>t0) = {k}/{n} = {k/n:.3f}, model {psi:.3f})')
    return pd.DataFrame(rows)


def table(df, path):
    out = [r'\begin{table}[!htbp]\centering\small',
           r'\caption{Real data: 95\% intervals from the comparator methods. For $S(t_0)$ the parametric '
           r'intervals estimate the model-implied $S_Y(t_0;\boldsymbol\theta)$; the last row of each panel '
           r'is the empirical proportion $\#\{y_i>t_0\}/n$ with its Clopper--Pearson interval, a model-free '
           r'reference for $P(Y>t_0)$.}', r'\label{tab:realdata_compare}',
           r'\resizebox{\linewidth}{!}{%', r'\begin{tabular}{@{}l' + 'c'*4 + r'@{}}', r'\toprule',
           r'Method & DS1 & DS2 & DS3 & DS4\\', r'\midrule']
    for tg in ['alpha', 'beta', 'S']:
        d = df[df.target.str.startswith(tg)] if tg == 'S' else df[df.target == tg]
        lab = {'alpha': r'$\alpha$', 'beta': r'$\beta$', 'S': r'$S(t_0)$, $t_0$ as in Section~9.1'}[tg]
        out.append(rf'\multicolumn{{5}}{{@{{}}l}}{{\textit{{{lab}}}}}\\')
        for m in dict.fromkeys(d.method):
            cells = []
            for ds in ['DS1', 'DS2', 'DS3', 'DS4']:
                r = d[(d.dataset == ds) & (d.method == m)]
                if not len(r): cells.append('--'); continue
                r = r.iloc[0]; f = '{:.3f}' if tg == 'S' else '{:.2f}'
                lo = f.format(r.lo) if np.isfinite(r.lo) else r'$-\infty$'
                hi = f.format(r.hi) if np.isfinite(r.hi) else r'$\infty$'
                cells.append(f'({lo}, {hi})')
            out.append(m + ' & ' + ' & '.join(cells) + r'\\')
    out += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
    open(path, 'w').write('\n'.join(out) + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--B', type=int, default=9999); a = ap.parse_args()
    os.makedirs(os.path.join(BASE, 'results'), exist_ok=True); os.makedirs(os.path.join(BASE, 'tables'), exist_ok=True)
    df = run(a.B)
    df.to_csv(os.path.join(BASE, 'results', 'QTEG_JEL_v11_realdata_compare.csv'), index=False)
    table(df, os.path.join(BASE, 'tables', 'tab_realdata_compare.tex'))
    print('wrote results/QTEG_JEL_v11_realdata_compare.csv and tables/tab_realdata_compare.tex')
