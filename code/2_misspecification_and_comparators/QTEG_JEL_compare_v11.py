#!/usr/bin/env python3
"""
QTEG_JEL_compare_v11.py  --  comparator study for the QTEG JEL paper (v55 revision)

Adds the comparators requested in the November 2026 reviews and compares them,
replicate by replicate, with the paper's main methods on IDENTICAL datasets
(same seeds as QTEG_JEL_Arctic_v10.py: rng = default_rng([BASE_SEED, scenario, n, rep])).

Methods (95% level)
  Parameters alpha, beta (target theta*):
    na, logna, sw, bajel, logbajel                              (as in the paper)
    jkn       jackknife-normal  Vbar +/- t_{n-1} sd(V)/sqrt(n)
    jknlog    jackknife-normal on the log scale
    plr       parametric profile likelihood-ratio interval
    pel       profile empirical likelihood on the score equations (Qin & Lawless 1994)
    bapel     balanced augmented profile EL (two points added to the 2-D estimating
              functions, s = 1.9; Emerson & Owen 2009)
    pbperc, pbbca     parametric bootstrap, percentile and BCa   (B = 999)
    npbperc, npbbca   nonparametric bootstrap, percentile and BCa
  Survival S(t0) at S = 0.9, 0.5, 0.1 (target S_Y(t0; theta*); also actual P_F(Y > t0)):
    na (logit Wald), sw, logitbajel, llbajel, llvcbajel   (as in the paper)
    cllwald   Wald on log(-log S)            (standard complementary log-log)
    llwald    Wald on the tail-matched log-log scale of the paper
    plr, pel, bapel, pbperc, pbbca, npbperc, npbbca
  Joint region for (alpha, beta) (coverage only):
    na, sw, bajel, logbajel (as in the paper), plr, pel (2-D score EL), bapel

Estimating functions (X = sqrt(Y)):  g(x; a, b) = ( log x - digamma(a) + log b ,  a/b - x ).
The MLE solves sum g = 0, so the score EL statistic is 0 at the MLE (just-identified case).
Profile EL for alpha: l(a) = min_b l(a, b); for beta: min over a; for S(t0) = psi:
min over a with b = gammainccinv(a, psi)/sqrt(t0).

Output per block: results/cmp_block_XX.npz with replicate-level coverage indicators and
lengths (for paired Monte Carlo standard errors), and results/cmp_block_XX.json (summary).

Usage
  python QTEG_JEL_compare_v11.py --list
  python QTEG_JEL_compare_v11.py --block 0 [--n_sim 5000]
  python QTEG_JEL_compare_v11.py --test            # 20 replications of block 0 -> results_test/
"""
import os, sys, json, time, argparse
import numpy as np
from scipy.special import gammaln, digamma, polygamma, gammaincc, gammainccinv
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import chi2, norm, t as tdist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import QTEG_JEL_Arctic_v10 as Q

VERSION = 'v11-compare'
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.environ.get('QTEG_CMP_RESULTS', os.path.join(BASE_DIR, 'results'))
os.makedirs(RESULTS_DIR, exist_ok=True)

NOMINAL = 0.95
SAMPLE_SIZES = [15, 30, 50, 100]
DESIGNS = Q.DESIGNS                      # all 11 designs, same order as the paper
N_BLOCKS = len(DESIGNS)*len(SAMPLE_SIZES)
B_BOOT = 999
BOOT_SEED = Q.BASE_SEED + 1              # bootstrap draws never touch the data stream
CHECKPOINT_EVERY = 250
S_BAL = Q.S_DEFAULT                      # 1.9

PAR_M = ['na', 'logna', 'sw', 'bajel', 'logbajel', 'jkn', 'jknlog', 'plr', 'pel', 'bapel',
         'pbperc', 'pbbca', 'npbperc', 'npbbca']
SURV_M = ['na', 'sw', 'logitbajel', 'llbajel', 'llvcbajel', 'cllwald', 'llwald', 'plr', 'pel', 'bapel',
          'pbperc', 'pbbca', 'npbperc', 'npbbca']
JOINT_M = ['na', 'sw', 'bajel', 'logbajel', 'plr', 'pel', 'bapel']
PAR_T = ['a', 'b']; SURV_T = ['s90', 's', 's10']


def block_design(block_id):
    return DESIGNS[block_id // len(SAMPLE_SIZES)], SAMPLE_SIZES[block_id % len(SAMPLE_SIZES)]

# ══════════════════════════════════════════════════════════════════════
# Likelihood and estimating functions on the X = sqrt(Y) scale
# ══════════════════════════════════════════════════════════════════════

def loglik(a, b, mx, mlx, n):
    """QTEG log-likelihood up to a constant (Jacobian of Y = X^2 is free of a, b)."""
    return n*(a*np.log(b) - gammaln(a) + (a - 1)*mlx - b*mx)

def inv_digamma(v, iters=50):
    """Solve digamma(a) = v (Minka's Newton)."""
    a = np.where(v >= -2.22, np.exp(v) + 0.5, -1.0/(v - digamma(1.0)))
    for _ in range(iters):
        a = a - (digamma(a) - v)/polygamma(1, a)
    return a

def gfun(x, lx, a, b):
    return np.column_stack([lx - digamma(a) + np.log(b), a/b - x])

def el_score(x, lx, a, b, bal=False):
    W = gfun(x, lx, a, b)
    return Q.el2(Q.bal_aug2(W, S_BAL) if bal else W)

def _minimise(f, centre, width=3.0):
    """min_u f(u) on [centre - width, centre + width] (bounded Brent)."""
    if not np.isfinite(centre):
        return np.inf, np.nan
    r = minimize_scalar(f, bounds=(centre - width, centre + width), method='bounded',
                        options={'xatol': 1e-7, 'maxiter': 200})
    return float(r.fun), float(r.x)

def invert(stat, centre, cut, half_width=8.0, step0=0.1):
    """Endpoints of {u: stat(u) <= cut} on a working scale u, expanding from centre.
    An endpoint is -inf/+inf when stat stays <= cut out to centre -/+ half_width
    (a bounded statistic, e.g. balanced augmented EL: the interval is open on that
    side); NaN only if root finding fails."""
    out = []
    for d in (-1, 1):
        u_in, step, val = centre, step0, (d*np.inf)
        lim = centre + d*half_width
        for _ in range(80):
            u_out = u_in + d*step
            if d*(u_out - lim) >= 0:
                u_out = lim
            try:
                crossed = stat(u_out) > cut
            except (ValueError, FloatingPointError):
                val = np.nan; break
            if crossed:
                try:
                    val = brentq(lambda u: stat(u) - cut, min(u_in, u_out), max(u_in, u_out), xtol=1e-7)
                except ValueError:
                    val = np.nan
                break
            if u_out == lim:
                break                                   # open on this side
            u_in, step = u_out, step*1.7
        out.append(val)
    return tuple(out)

# ── profile statistics ────────────────────────────────────────────────

def make_profiles(y, fit):
    x = np.sqrt(y); lx = np.log(x); n = len(y)
    mx, mlx = x.mean(), lx.mean()
    ah, bh = fit['alpha'], fit['beta']; l_hat = loglik(ah, bh, mx, mlx, n)

    # parametric profile log-likelihood ratios
    def plr_a(la):
        a = np.exp(la); return 2*(l_hat - loglik(a, a/mx, mx, mlx, n))
    def plr_b(lb):
        b = np.exp(lb); a = float(inv_digamma(lb + mlx)); return 2*(l_hat - loglik(a, b, mx, mlx, n))
    def plr_s(t0):
        st = np.sqrt(t0)
        def f(psi):
            # max over a of loglik(a, b(a, psi))
            g = lambda la: -loglik(np.exp(la), gammainccinv(np.exp(la), psi)/st, mx, mlx, n)
            v, _ = _minimise(g, np.log(ah)); return 2*(l_hat + v)
        return f
    def plr_joint(a, b): return 2*(l_hat - loglik(a, b, mx, mlx, n))

    # profile score EL
    def pel_a(la, bal=False):
        a = np.exp(la); return _minimise(lambda lb: el_score(x, lx, a, np.exp(lb), bal), np.log(a/mx))[0]
    def pel_b(lb, bal=False):
        b = np.exp(lb); a0 = float(inv_digamma(lb + mlx))
        return _minimise(lambda la: el_score(x, lx, np.exp(la), b, bal), np.log(a0))[0]
    def pel_s(t0, bal=False):
        st = np.sqrt(t0)
        def f(psi):
            return _minimise(lambda la: el_score(x, lx, np.exp(la), gammainccinv(np.exp(la), psi)/st, bal),
                             np.log(ah))[0]
        return f
    return dict(x=x, lx=lx, mx=mx, mlx=mlx, plr_a=plr_a, plr_b=plr_b, plr_s=plr_s, plr_joint=plr_joint,
                pel_a=pel_a, pel_b=pel_b, pel_s=pel_s)

# ── bootstrap ─────────────────────────────────────────────────────────

def boot_fits(X):
    """Vectorised gamma MLE for each row of X (B x n) on the sqrt scale."""
    mx = X.mean(1); mlx = np.log(X).mean(1); s = np.log(mx) - mlx
    ok = np.isfinite(s) & (s > 0)
    a = np.full(len(s), np.nan); a[ok] = Q.solve_alpha(s[ok]); return a, a/mx

def bca(theta_b, theta_hat, loo, nominal=NOMINAL):
    tb = theta_b[np.isfinite(theta_b)]
    if len(tb) < 50: return (np.nan, np.nan)
    p0 = (np.sum(tb < theta_hat) + 0.5*np.sum(tb == theta_hat))/len(tb)
    if p0 <= 0 or p0 >= 1: return (np.nan, np.nan)
    z0 = norm.ppf(p0); d = loo.mean() - loo
    den = 6*np.sum(d**2)**1.5; acc = np.sum(d**3)/den if den > 0 else 0.0
    out = []
    for q in (0.5 - nominal/2, 0.5 + nominal/2):
        zq = norm.ppf(q); w = z0 + (z0 + zq)/(1 - acc*(z0 + zq))
        out.append(np.quantile(tb, norm.cdf(w)))
    return tuple(out)

def perc(theta_b, nominal=NOMINAL):
    tb = theta_b[np.isfinite(theta_b)]
    if len(tb) < 50: return (np.nan, np.nan)
    return tuple(np.quantile(tb, [0.5 - nominal/2, 0.5 + nominal/2]))

# ══════════════════════════════════════════════════════════════════════
# One replicate
# ══════════════════════════════════════════════════════════════════════

def replicate(y, fit, pv, t0s, n, rng_b, timings):
    cut1 = chi2.ppf(NOMINAL, 1); cut2 = chi2.ppf(NOMINAL, 2)
    z = norm.ppf(0.5 + NOMINAL/2); tq = tdist.ppf(0.5 + NOMINAL/2, n - 1)
    P = make_profiles(y, fit); ah, bh = fit['alpha'], fit['beta']
    CI = {}

    def tm(key, fn):
        t = time.perf_counter(); v = fn(); timings.setdefault(key, []).append(1e3*(time.perf_counter() - t)); return v

    # ---- parameters ----
    for p in PAR_T:
        j = 0 if p == 'a' else 1; th = ah if p == 'a' else bh
        se = np.sqrt(fit['cov'][j, j]); V = pv['pv_a'] if p == 'a' else pv['pv_b']
        VL = pv['pv_la'] if p == 'a' else pv['pv_lb']
        ses = np.sqrt(fit['cov_sw'][j, j])
        CI[('na', p)] = Q.wald(th, se, NOMINAL); CI[('logna', p)] = Q.logwald(th, se, NOMINAL)
        CI[('sw', p)] = Q.wald(th, ses, NOMINAL)
        CI[('bajel', p)] = Q.el_ci(Q.bajel_ratio, V, NOMINAL)
        CI[('logbajel', p)] = tm(f'logbajel_{p}', lambda: tuple(np.exp(Q.el_ci(Q.bajel_ratio, VL, NOMINAL))))
        sj = V.std(ddof=1)/np.sqrt(n); CI[('jkn', p)] = (V.mean() - tq*sj, V.mean() + tq*sj)
        sl = VL.std(ddof=1)/np.sqrt(n); CI[('jknlog', p)] = (np.exp(VL.mean() - tq*sl), np.exp(VL.mean() + tq*sl))
        plr = P['plr_a'] if p == 'a' else P['plr_b']
        CI[('plr', p)] = tm(f'plr_{p}', lambda: tuple(np.exp(invert(plr, np.log(th), cut1))))
        pel = P['pel_a'] if p == 'a' else P['pel_b']
        CI[('pel', p)] = tm(f'pel_{p}', lambda: tuple(np.exp(invert(lambda u: pel(u, False), np.log(th), cut1))))
        CI[('bapel', p)] = tm(f'bapel_{p}', lambda: tuple(np.exp(invert(lambda u: pel(u, True), np.log(th), cut1))))

    # ---- survival ----
    surv_ref = {}
    for k, t0 in t0s.items():
        sv = Q.surv_pseudovalues(pv, t0); psi = sv['psi']
        cis, _, var_m = Q.surv_intervals(fit, pv, sv, t0, NOMINAL)
        cis.pop('_rho_ll', None)
        CI[('sw', k)] = cis['sw']; CI[('logitbajel', k)] = cis['logitbajel']
        CI[('na', k)] = cis['na']; CI[('llbajel', k)] = cis['llbajel']; CI[('llvcbajel', k)] = cis['llvcbajel']
        se = np.sqrt(max(var_m, 0.0)); pc = float(np.clip(psi, 1e-10, 1 - 1e-10))
        # standard complementary log-log Wald: u = log(-log S), du/dS = 1/(S log S)
        u = np.log(-np.log(pc)); su = se/abs(pc*np.log(pc))
        CI[('cllwald', k)] = tuple(sorted(np.exp(-np.exp(np.array([u - z*su, u + z*su])))))
        lw = sv['ll_lower']; h, hinv, dh = Q.ll_transform(lw)
        uu = float(h(pc)); suu = se*abs(float(dh(pc)))
        CI[('llwald', k)] = tuple(sorted([float(hinv(uu - z*suu)), float(hinv(uu + z*suu))]))
        lg = lambda q: np.log(q/(1 - q)); ex = lambda v: 1/(1 + np.exp(-v))
        f_plr = P['plr_s'](t0)
        CI[('plr', k)] = tm(f'plr_{k}', lambda: tuple(ex(np.array(invert(lambda v: f_plr(ex(v)), lg(pc), cut1)))))
        f_pel = P['pel_s'](t0, False); f_bap = P['pel_s'](t0, True)
        CI[('pel', k)] = tm(f'pel_{k}', lambda: tuple(ex(np.array(invert(lambda v: f_pel(ex(v)), lg(pc), cut1)))))
        CI[('bapel', k)] = tm(f'bapel_{k}', lambda: tuple(ex(np.array(invert(lambda v: f_bap(ex(v)), lg(pc), cut1)))))
        surv_ref[k] = (psi, sv)

    # ---- bootstrap (parametric and nonparametric), B draws ----
    t = time.perf_counter()
    x = P['x']
    Xp = rng_b.gamma(ah, 1.0/bh, size=(B_BOOT, n))
    Xn = x[rng_b.integers(0, n, size=(B_BOOT, n))]
    for tag, X in (('pb', Xp), ('npb', Xn)):
        a_b, b_b = boot_fits(X)
        for p, tb, th, loo in (('a', a_b, ah, pv['loo_alpha']), ('b', b_b, bh, pv['loo_beta'])):
            CI[(tag + 'perc', p)] = perc(tb); CI[(tag + 'bca', p)] = bca(tb, th, loo)
        for k, t0 in t0s.items():
            sb = gammaincc(a_b, b_b*np.sqrt(t0)); psi = surv_ref[k][0]
            loo_s = gammaincc(pv['loo_alpha'], pv['loo_beta']*np.sqrt(t0))
            CI[(tag + 'perc', k)] = perc(sb); CI[(tag + 'bca', k)] = bca(sb, psi, loo_s)
    timings.setdefault('boot_all', []).append(1e3*(time.perf_counter() - t))
    return CI, P


def joint_stats(fit, pv, P, a_t, b_t):
    th2 = np.array([a_t, b_t])
    d = np.array([fit['alpha'], fit['beta']]) - th2
    VL2 = np.column_stack([pv['pv_la'], pv['pv_lb']]); V2 = np.column_stack([pv['pv_a'], pv['pv_b']])
    return dict(na=float(d @ np.linalg.solve(fit['cov'], d)),
                sw=float(d @ np.linalg.solve(fit['cov_sw'], d)),
                bajel=Q.joint_stat('bajel', V2, th2),
                logbajel=Q.joint_stat('bajel', VL2, np.log(th2)),
                plr=P['plr_joint'](a_t, b_t),
                pel=el_score(P['x'], P['lx'], a_t, b_t, False),
                bapel=el_score(P['x'], P['lx'], a_t, b_t, True))

# ══════════════════════════════════════════════════════════════════════
# Block
# ══════════════════════════════════════════════════════════════════════

def _keys():
    k = [(m, p) for p in PAR_T for m in PAR_M] + [(m, s) for s in SURV_T for m in SURV_M]
    return k, [f'{m}_{t}' for m, t in k]

def run_block(block_id, n_sim):
    d, n = block_design(block_id)
    a_t, b_t, gen, sf_pop = Q.design_truth_full(d)
    t0s = {k: Q.qteg_quantile_sf(S, a_t, b_t) for k, S in Q.SURV_LEVELS.items()}
    psi_t = {k: float(Q.qteg_sf(t, a_t, b_t)) for k, t in t0s.items()}
    psi_pop = {k: sf_pop(t) for k, t in t0s.items()}
    truth = {'a': a_t, 'b': b_t, **psi_t}
    keys, names = _keys(); jn = [f'joint_{m}' for m in JOINT_M]
    path = os.path.join(RESULTS_DIR, f'cmp_block_{block_id:02d}')
    cover = np.full((n_sim, len(keys)), -1, np.int8); length = np.full((n_sim, len(keys)), np.nan, np.float32)
    cover_pop = np.full((n_sim, len(SURV_T)*len(SURV_M)), -1, np.int8)
    jcov = np.full((n_sim, len(JOINT_M)), -1, np.int8)
    timings, start = {}, 0
    if os.path.exists(path + '_partial.npz'):
        z = np.load(path + '_partial.npz', allow_pickle=True)
        if int(z['n_sim']) == n_sim:
            start = int(z['rep_done']); cover[:start] = z['cover'][:start]; length[:start] = z['length'][:start]
            cover_pop[:start] = z['cover_pop'][:start]; jcov[:start] = z['jcov'][:start]
            timings = json.loads(str(z['timings']))
            print(f'  resuming from rep {start}', flush=True)
    print(f"Block {block_id:02d} | Sc.{d['scenario']} {Q.design_label(d)} | n={n} | "
          f"alpha*={a_t:.4f} beta*={b_t:.4f} | n_sim={n_sim}", flush=True)
    t_start = time.time()
    for rep in range(start, n_sim):
        rng = np.random.default_rng([Q.BASE_SEED, d['scenario'], n, rep])      # paper's data stream
        rng_b = np.random.default_rng([BOOT_SEED, d['scenario'], n, rep])
        y = gen(n, rng); fit = Q.qteg_mle(y)
        if fit is None: continue
        pv = Q.compute_pseudovalues(y, fit)
        CI, P = replicate(y, fit, pv, t0s, n, rng_b, timings)
        for i, (m, tt) in enumerate(keys):
            lo, hi = CI[(m, tt)]
            if not (np.isnan(lo) or np.isnan(hi)):          # +/-inf allowed: open interval
                lo, hi = min(lo, hi), max(lo, hi)
                cover[rep, i] = int(lo <= truth[tt] <= hi); length[rep, i] = hi - lo
        for i, (m, tt) in enumerate([(m, s) for s in SURV_T for m in SURV_M]):
            lo, hi = CI[(m, tt)]
            if not (np.isnan(lo) or np.isnan(hi)):
                cover_pop[rep, i] = int(min(lo, hi) <= psi_pop[tt] <= max(lo, hi))
        js = joint_stats(fit, pv, P, a_t, b_t); cut2 = chi2.ppf(NOMINAL, 2)
        for i, m in enumerate(JOINT_M):
            if np.isfinite(js[m]): jcov[rep, i] = int(js[m] <= cut2)
        if (rep + 1) % CHECKPOINT_EVERY == 0 or rep + 1 == n_sim:
            np.savez_compressed(path + '_partial.npz', cover=cover, length=length, cover_pop=cover_pop,
                                jcov=jcov, rep_done=rep + 1, n_sim=n_sim, timings=json.dumps(timings))
            el = time.time() - t_start
            print(f'  rep {rep+1}/{n_sim}  {el/60:.1f} min elapsed', flush=True)
    meta = dict(block_id=block_id, scenario=d['scenario'], design=Q.design_label(d), kind=d['kind'], n=n,
                alpha_t=a_t, beta_t=b_t, version=VERSION, n_sim=n_sim, B=B_BOOT,
                **{f't0_{k}': v for k, v in t0s.items()}, **{f'psi_true_{k}': v for k, v in psi_t.items()},
                **{f'psi_pop_{k}': v for k, v in psi_pop.items()},
                timing_ms={k: float(np.mean(v)) for k, v in timings.items()})
    np.savez_compressed(path + '.npz', cover=cover, length=length, cover_pop=cover_pop, jcov=jcov,
                        names=np.array(names), names_pop=np.array([f'{m}_{s}' for s in SURV_T for m in SURV_M]),
                        names_joint=np.array(jn), meta=json.dumps(meta))
    json.dump(meta, open(path + '.json', 'w'), indent=1)
    if os.path.exists(path + '_partial.npz'): os.remove(path + '_partial.npz')
    print(f'Block {block_id:02d} done in {(time.time()-t_start)/60:.1f} min', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--block', type=int); ap.add_argument('--n_sim', type=int, default=5000)
    ap.add_argument('--list', action='store_true'); ap.add_argument('--test', action='store_true')
    a = ap.parse_args()
    if a.list:
        for b in range(N_BLOCKS):
            d, n = block_design(b); print(f'{b:3d}  Sc.{d["scenario"]:<3d} n={n:<4d} {Q.design_label(d)}')
    elif a.test:
        RESULTS_DIR = os.path.join(BASE_DIR, 'results_test'); os.makedirs(RESULTS_DIR, exist_ok=True)
        t = time.time()
        run_block(0 if a.block is None else a.block, 20)
        print(f'TEST OK: {time.time()-t:.1f} s for 20 replications')
    else:
        run_block(a.block, a.n_sim)
