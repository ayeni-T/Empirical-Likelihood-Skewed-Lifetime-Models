"""
Variance ratio r = sigma_mod / sigma_tau at the pseudo-true parameter (Remark 5.6).

For each misspecified design (Sc. 6, 7, 10, 11) and each target
tau in {alpha, beta, S_Y(t0) at S = 0.9, S_Y(t0) at S = 0.1}:

  sigma_mod^2 = g' I^{-1} g                 (model-based / NA variance)
  sigma_tau^2 = g' I^{-1} K I^{-1} g        (sandwich variance = Var IF_tau)

where X = sqrt(Y) ~ Gamma(alpha, beta) under the working model, I is the
gamma Fisher information at theta*, K = Var_F(score) under the true
generator F, and g = d tau / d theta at theta*.  K is estimated from
N_MC draws of the design's own generator (seeded).  The implied limiting
coverage of the NA interval is 2*Phi(z_{0.975} r) - 1; it is compared with
the simulated NA coverage at n = 200 from the v10 results file.

Output: saved_results/QTEG_JEL_v11_variance_ratio.csv
Run from this folder:  python QTEG_JEL_variance_ratio_v11.py
"""
import os, sys
import numpy as np, pandas as pd
from scipy.special import polygamma, gammaincc, digamma
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import QTEG_JEL_Arctic_v10 as Q

N_MC, SEED = 4_000_000, 20261215
SCEN = [6, 7, 10, 11]
RES = os.path.join(HERE, '..', '..', 'saved_results')
Z = norm.ppf(0.975)

def main():
    rng = np.random.default_rng(SEED)
    sim = pd.read_csv(os.path.join(RES, 'QTEG_JEL_v10_results.csv'))
    rows = []
    for sc in SCEN:
        blk = [b for b in range(66)
               if Q.block_design(b)[0]['scenario'] == sc and Q.block_design(b)[1] == 200][0]
        d, _ = Q.block_design(blk)
        a, b, gen, _ = Q.design_truth_full(d)
        x = np.sqrt(gen(N_MC, rng))
        s = np.vstack([np.log(b) + np.log(x) - digamma(a), a / b - x])   # gamma score of X
        I = np.array([[polygamma(1, a), -1 / b], [-1 / b, a / b**2]])
        Ii = np.linalg.inv(I); V = Ii @ np.cov(s) @ Ii
        grads = {'a': np.array([1.0, 0.0]), 'b': np.array([0.0, 1.0])}
        for key, S in (('s90', 0.9), ('s10', 0.1)):
            t0 = Q.qteg_quantile_sf(S, a, b); h = 1e-6
            f = lambda aa, bb: gammaincc(aa, bb * np.sqrt(t0))
            grads[key] = np.array([(f(a + h, b) - f(a - h, b)) / (2 * h),
                                   (f(a, b + h) - f(a, b - h)) / (2 * h)])
        srow = sim[(sim.scenario == sc) & (sim.n == 200) & (sim.nominal.round(2) == 0.95)]
        for key, g in grads.items():
            r = np.sqrt(g @ Ii @ g / (g @ V @ g))
            rows.append(dict(scenario=sc, target=key, alpha_star=a, beta_star=b, r=r,
                             na_limit=100 * (2 * norm.cdf(Z * r) - 1),
                             na_cp_n200=float(srow['cp_na_' + key].iloc[0]) if len(srow) else np.nan))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, 'QTEG_JEL_v11_variance_ratio.csv'), index=False)
    print(out.round(3).to_string(index=False))

if __name__ == '__main__':
    main()
