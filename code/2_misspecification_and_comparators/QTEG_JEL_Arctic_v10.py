"""
QTEG_JEL_Arctic_v10.py
===========================================================================
ARCTIC HPC simulation and real-data analysis for
  "Empirical Likelihood Inference for Skewed Lifetime Models:
   A Jackknife Approach for the QTEG Distribution"
  Taiwo Michael Ayeni and Yichuan Zhao, Georgia State University, 2026

v10 = additional misspecification run (review of 2026-11).  Same code, seeds
and methods as v9; changes:
  * two new misspecified designs:
      Sc.10  sqrt(Y) = G^2, G ~ Gamma(2, 1)  (generalized gamma, heavier tail)
      Sc.11  QTEG(3, 1) with 5% of observations multiplied by 50 (large outliers)
  * every misspecified design (Sc.6, 7, 10, 11) also scores the survival
    intervals against the ACTUAL population survival P_F(Y > t0), columns
    cp_<method>_<s90|s|s10>_pop; the default columns keep the model-implied
    target S_Y(t0; theta*) at the pseudo-true parameter
  * N_RAYS can be set from the command line (--n_rays) for the polygon check
  Run only the misspecified blocks (python QTEG_JEL_Arctic_v10.py --list):
      Sc.6: 30-35, Sc.7: 36-41, Sc.10: 54-59, Sc.11: 60-65
  Sc.6 and Sc.7 reproduce v9 exactly (same seeds) and add the _pop columns.

v9 = complete rerun.  Changes vs v8 (datasets, seeds and all parameter
methods identical, so alpha/beta results reproduce v8 exactly):
  * survival S(t0): tail-matched log-log pseudo-values,
        h(p) = log(-log p)        if S-hat(t0) <  0.5
        h(p) = log(-log(1 - p))   if S-hat(t0) >= 0.5,
    with new intervals LL-JEL, LL-BAJEL, LL-VCJEL (rho from the
    delta-method model variance h'(S-hat)^2 g' Sigma g) and LL-VCBAJEL
    (VCJEL rescaling followed by BAJEL augmentation, s = 1.9)
  * joint-region areas on ALL replications (N_AREA = 5000, was 500), with
    sums of squares and cross-products so the Monte Carlo standard error
    of each area ratio is reported by --merge

v8 = complete rerun from scratch.  Changes vs v7 (driven by the Oct-2026
reviews):
  * sample sizes n = 15, 20, 30, 50, 100, 200                     (W4)
  * two new QTEG designs with large shape, alpha = 5 and 10, covering the
    real-data fits (alpha-hat = 4.0-9.2)                          (W4)
  * new benchmarks for alpha, beta: log-scale Wald (logna), sandwich Wald
    (sw) and log-scale sandwich Wald (logsw)                      (W1, Rev-1)
  * survival S(t0) at three time points: S(t0) = 0.9, 0.5, 0.1 under the
    (pseudo-)true model; new logit-scale JEL / BAJEL intervals and a
    logit sandwich Wald                                           (W6, A2)
  * joint (alpha, beta) region: coverage of NA, SW, JEL, BAJEL, log-BAJEL
    and average AREA of every region (EL areas by polar boundary
    tracing on the first N_AREA replications)                     (W5)
  * tuning-constant sensitivity at the 95% level: BAJEL / log-BAJEL with
    s = 1.5, 1.9, 2.5; VCJEL with floor 0.1, 0.3, 0.5, and the
    frequency with which the floor binds                          (W3, Rev-1 2.3)
  * diagnostics saved for the paper: skewness / kurtosis of the
    pseudo-values, skewness of alpha-hat and log alpha-hat, tail
    probabilities of the studentised pseudo-value mean (Table 1),
    n(1 - rho_n)                                                 (A2, Sec 7.3)
  * real data: all methods, three survival time points per dataset,
    drop-minimum refit (alpha-hat, SE ratio, intervals) and parametric
    bootstrap goodness-of-fit p-values (sample-minimum and
    Anderson-Darling statistics)                                  (Rev-1 2.5)
  * seeds depend on (scenario, n, rep) only, so adding designs or sample
    sizes never changes existing datasets.

Usage
  python QTEG_JEL_Arctic_v10.py --list               # show block ids
  python QTEG_JEL_Arctic_v10.py --test               # quick check, 1 block
  python QTEG_JEL_Arctic_v10.py --block 7            # one block (SLURM task)
  python QTEG_JEL_Arctic_v10.py --merge              # merge block JSONs -> CSVs
  python QTEG_JEL_Arctic_v10.py --realdata           # real-data analysis
"""

import numpy as np
from scipy.special import gammaln, digamma, polygamma, gammaincc, gammaincinv
from scipy.optimize import brentq
from scipy.stats import chi2, norm, skew, kurtosis
import json, os, argparse, time, csv
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

VERSION = 'v10'

# ── Paths ─────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
LOGS_DIR    = os.path.join(BASE_DIR, "logs")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

# ── Simulation settings ───────────────────────────────────────────────
N_SIM_DEFAULT    = 5000
N_AREA           = 5000           # replications with EL joint-region areas (all)
N_RAYS           = 36             # boundary points per EL region
BASE_SEED        = 20261027
CHECKPOINT_EVERY = 250
NOMINALS         = [0.90, 0.95, 0.99]
SENS_NOMINAL     = 0.95           # tuning-constant sensitivity level
TIMING_NOMINAL   = 0.95
SAMPLE_SIZES     = [15, 20, 30, 50, 100, 200]
S_DEFAULT, S_GRID         = 1.9, [1.5, 2.5]       # BAJEL constant
FLOOR_DEFAULT, FLOOR_GRID = 0.3, [0.1, 0.5]       # VCJEL lower clip
SURV_LEVELS = {'s90': 0.9, 's': 0.5, 's10': 0.1}  # S(t0) at the (pseudo-)true model

#   kind 'qteg'   : Y = X^2, X ~ Gamma(alpha, rate beta)
#   kind 'lnorm'  : sqrt(Y) ~ lognormal(0, sx)                      (misspecified)
#   kind 'contam' : QTEG(alpha, beta); each obs divided by 50 w.p. 0.05 (misspecified)
DESIGNS = [
    dict(scenario=1, kind='qteg',   alpha=1.5,  beta=0.5),
    dict(scenario=2, kind='qteg',   alpha=2.0,  beta=1.0),
    dict(scenario=3, kind='qteg',   alpha=3.0,  beta=2.0),
    dict(scenario=4, kind='qteg',   alpha=0.5,  beta=1.0),
    dict(scenario=5, kind='qteg',   alpha=1.0,  beta=1.0),
    dict(scenario=6, kind='lnorm',  sx=1/np.sqrt(2.0)),
    dict(scenario=7, kind='contam', alpha=3.0,  beta=1.0, eps=0.05, shrink=50.0),
    dict(scenario=8, kind='qteg',   alpha=5.0,  beta=1.0),
    dict(scenario=9, kind='qteg',   alpha=10.0, beta=1.0),
    dict(scenario=10, kind='ggamma', k=2.0, power=2.0),
    dict(scenario=11, kind='contam', alpha=3.0, beta=1.0, eps=0.05, shrink=1/50.0),
]
MISSPEC_RUN_BLOCKS = '30-41,54-65'   # Sc.6, 7, 10, 11
N_BLOCKS = len(DESIGNS) * len(SAMPLE_SIZES)

PAR_METHODS   = ['na', 'logna', 'sw', 'logsw', 'jel', 'bajel', 'logjel', 'logbajel', 'vcjel']
PAR_SENS      = ['bajel_s15', 'bajel_s25', 'logbajel_s15', 'logbajel_s25',
                 'vcjel_f01', 'vcjel_f05']
SURV_METHODS  = ['na', 'sw', 'jel', 'vcjel', 'bajel', 'logitjel', 'logitbajel',
                 'lljel', 'llbajel', 'llvcjel', 'llvcbajel']
SURV_SENS     = ['vcjel_f01', 'vcjel_f05']
JOINT_METHODS = ['na', 'sw', 'jel', 'bajel', 'logbajel']


def block_design(block_id):
    return DESIGNS[block_id // len(SAMPLE_SIZES)], SAMPLE_SIZES[block_id % len(SAMPLE_SIZES)]

# ══════════════════════════════════════════════════════════════════════
# QTEG model, MLE, information, sandwich
# ══════════════════════════════════════════════════════════════════════

def qteg_logpdf(y, alpha, beta):
    return (alpha*np.log(beta) - np.log(2.0) - gammaln(alpha)
            + ((alpha-2)/2.0)*np.log(y) - beta*np.sqrt(y))

def qteg_sf(y, alpha, beta):
    return gammaincc(alpha, beta*np.sqrt(np.maximum(y, 1e-300)))

def qteg_quantile_sf(S, alpha, beta):
    """t with S(t) = S."""
    return float((gammaincinv(alpha, 1.0 - S)/beta)**2)

def qteg_sample(alpha, beta, n, rng):
    return rng.gamma(alpha, 1.0/beta, n)**2


def solve_alpha(s, iters=60, tol=1e-13):
    """Solve log(a) - digamma(a) = s (> 0), vectorised; Newton from Minka (2002)."""
    s = np.atleast_1d(np.asarray(s, float))
    a = (3.0 - s + np.sqrt((s - 3.0)**2 + 24.0*s))/(12.0*s)
    for _ in range(iters):
        g = np.log(a) - digamma(a) - s
        dg = 1.0/a - polygamma(1, a)
        a_new = a - g/dg
        a_new = np.where(a_new > 0, a_new, a/2.0)
        done = np.all(np.abs(a_new - a) <= tol*np.maximum(1.0, a))
        a = a_new
        if done:
            break
    return a


def info1(a, b):
    return np.array([[polygamma(1, a), -1.0/b], [-1.0/b, a/b**2]])


def qteg_mle(y):
    """MLE, model-based covariance and sandwich covariance.  For continuous
    data s = log(mean x) - mean(log x) > 0 by strict Jensen unless all x
    are equal, so the MLE exists and is unique with probability one."""
    y = np.asarray(y, float)
    if np.any(y <= 0) or len(y) < 3:
        return None
    x = np.sqrt(y); n = len(y)
    mx = x.mean(); ml = np.log(x).mean(); s = np.log(mx) - ml
    if not np.isfinite(s) or s <= 0:
        return None
    a = float(solve_alpha(s)[0]); b = a/mx
    I1 = info1(a, b); Ii = np.linalg.inv(I1)
    cov = Ii/n
    S = np.column_stack([np.log(b) - digamma(a) + np.log(x), a/b - x])
    cov_sw = Ii @ (S.T @ S/n) @ Ii/n
    return dict(alpha=a, beta=b, cov=cov, cov_sw=cov_sw,
                se_alpha=float(np.sqrt(cov[0, 0])), se_beta=float(np.sqrt(cov[1, 1])),
                cov_ab=float(cov[0, 1]), n=n,
                logL=float(np.sum(qteg_logpdf(y, a, b))))


def compute_pseudovalues(y, fit):
    """All n leave-one-out MLEs from one vectorised scalar root solve."""
    y = np.asarray(y, float); n = len(y)
    a, b = fit['alpha'], fit['beta']
    x = np.sqrt(y); lx = np.log(x)
    mx_i = (x.sum() - x)/(n - 1); ml_i = (lx.sum() - lx)/(n - 1)
    s_i = np.log(mx_i) - ml_i
    ok = np.isfinite(s_i) & (s_i > 0)
    la = np.full(n, a); lb = np.full(n, b)
    if ok.any():
        ai = solve_alpha(s_i[ok]); la[ok] = ai; lb[ok] = ai/mx_i[ok]
    return dict(alpha=a, beta=b, n=n, loo_alpha=la, loo_beta=lb,
                n_loo_fail=int((~ok).sum()),
                pv_a=n*a - (n-1)*la, pv_b=n*b - (n-1)*lb,
                pv_la=n*np.log(a) - (n-1)*np.log(la),
                pv_lb=n*np.log(b) - (n-1)*np.log(lb))


def surv_pseudovalues(pv, t0):
    n = pv['n']
    psi = float(qteg_sf(t0, pv['alpha'], pv['beta']))
    psi_i = qteg_sf(t0, pv['loo_alpha'], pv['loo_beta'])
    lg = lambda p: np.log(np.clip(p, 1e-12, 1-1e-12)/(1 - np.clip(p, 1e-12, 1-1e-12)))
    lower = psi < 0.5                       # tail-matched log-log transform
    h, _, dh = ll_transform(lower)
    return dict(psi=psi, V=n*psi - (n-1)*psi_i, VL=n*lg(psi) - (n-1)*lg(psi_i),
                VLL=n*h(psi) - (n-1)*h(psi_i), ll_lower=lower, ll_dh=float(dh(psi)))


def ll_transform(lower):
    """(h, h^{-1}, h') of the tail-matched log-log transform:
       lower tail  h(p) = log(-log p);  upper tail  h(p) = log(-log(1-p))."""
    c = lambda p: np.clip(p, 1e-12, 1-1e-12)
    if lower:
        return (lambda p: np.log(-np.log(c(p))), lambda u: np.exp(-np.exp(u)),
                lambda p: 1/(c(p)*np.log(c(p))))
    return (lambda p: np.log(-np.log(1 - c(p))), lambda u: 1 - np.exp(-np.exp(u)),
            lambda p: 1/((1 - c(p))*np.log(1 - c(p))))


def ll_back(ci, lower):
    """Map an interval for h(psi) back to psi (h is decreasing in the lower tail)."""
    if not (np.isfinite(ci[0]) and np.isfinite(ci[1])): return (np.nan, np.nan)
    inv = ll_transform(lower)[1]; a, b = float(inv(ci[0])), float(inv(ci[1]))
    return (min(a, b), max(a, b))


def grad_sf(a, b, t0, h=1e-6):
    return np.array([(qteg_sf(t0, a+h, b) - qteg_sf(t0, a-h, b))/(2*h),
                     (qteg_sf(t0, a, b+h) - qteg_sf(t0, a, b-h))/(2*h)])

# ══════════════════════════════════════════════════════════════════════
# Empirical likelihood
# ══════════════════════════════════════════════════════════════════════

def _el_stat(W):
    """-2 log EL ratio for H0: E W = 0 (1-D); inf outside the convex hull."""
    wmax, wmin = W.max(), W.min()
    if not (wmax > 0 and wmin < 0):
        return np.inf
    lo = (-1.0/wmax)*(1.0 - 1e-10); hi = (-1.0/wmin)*(1.0 - 1e-10)
    g = lambda lam: np.sum(W/(1.0 + lam*W))
    try:
        lam = brentq(g, lo, hi, xtol=1e-14, rtol=1e-12, maxiter=300)
    except ValueError:
        return np.inf
    arg = 1.0 + lam*W
    if np.any(arg <= 0):
        return np.inf
    return float(2.0*np.sum(np.log(arg)))


def jel_ratio(V, th):
    return _el_stat(np.asarray(V, float) - th)


def make_bajel(s):
    def bajel_ratio(V, th):
        """Balanced augmentation (Emerson & Owen 2009; Zhao, Su & Yang 2020)."""
        W = np.asarray(V, float) - th; Wb = W.mean()
        cu = np.sign(Wb)*W.std(ddof=1)
        return _el_stat(np.concatenate([W, [-s*cu, 2.0*Wb + s*cu]]))
    return bajel_ratio

bajel_ratio = make_bajel(S_DEFAULT)
BAJEL_BY_S = {s: make_bajel(s) for s in [S_DEFAULT] + S_GRID}

_CAP = 1e8

def _endpoint(f, centre, direction, scale):
    t_in, step = centre, scale
    for _ in range(80):
        t_out = t_in + direction*step
        if f(t_out) > 0:
            return brentq(f, min(t_in, t_out), max(t_in, t_out),
                          xtol=1e-10*max(1.0, abs(centre)), maxiter=200)
        t_in = t_out; step *= 1.6
    return np.nan


def el_ci(ratio_fn, V, nominal):
    """Exact inversion of {theta: ratio <= chi2_1 quantile}."""
    V = np.asarray(V, float); cut = chi2.ppf(nominal, 1)
    centre = float(V.mean())
    r0 = ratio_fn(V, centre)
    if not np.isfinite(r0) or r0 > cut:
        return (np.nan, np.nan)
    scale = V.std(ddof=1)/np.sqrt(len(V))
    if not scale > 0:
        return (np.nan, np.nan)
    f = lambda t: min(ratio_fn(V, t), _CAP) - cut
    try:
        return (float(_endpoint(f, centre, -1, scale)), float(_endpoint(f, centre, +1, scale)))
    except (ValueError, RuntimeError):
        return (np.nan, np.nan)


def vc_rescale(V, var_model, n, floor=FLOOR_DEFAULT):
    """VCJEL: rho = sd_model/sd_jack clipped to [floor, 1]; returns V_cal, rho, raw ratio."""
    V = np.asarray(V, float); sd = V.std(ddof=1)
    raw = np.sqrt(n*var_model)/sd if (sd > 0 and var_model > 0) else 1.0
    rho = float(np.clip(raw, floor, 1.0))
    return V.mean() + rho*(V - V.mean()), rho, float(raw)

# ── 2-D EL for the joint region ───────────────────────────────────────

def _ls(z, eps):
    out = np.empty_like(z); ok = z >= eps
    out[ok] = np.log(z[ok]); zz = z[~ok]
    out[~ok] = np.log(eps) - 1.5 + 2*zz/eps - zz**2/(2*eps**2)
    return out

def el2(W, iters=100):
    """-2 log EL ratio for H0: E W = 0, W (m x 2); Owen's pseudo-log + damped Newton."""
    m = W.shape[0]; eps = 1.0/m; lam = np.zeros(2)
    f = lambda l: np.sum(_ls(1 + W @ l, eps)); fl = 0.0
    for _ in range(iters):
        z = 1 + W @ lam
        d1 = np.where(z >= eps, 1/z, 2/eps - z/eps**2)
        d2 = np.where(z >= eps, -1/z**2, -1/eps**2)
        g = W.T @ d1; H = (W*d2[:, None]).T @ W
        try:
            step = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        t = 1.0
        while t > 1e-10:
            ln = lam + t*step; fn = f(ln)
            if fn >= fl - 1e-14: break
            t /= 2
        conv = abs(fn - fl) < 1e-12 and np.max(np.abs(t*step)) < 1e-10
        lam, fl = ln, fn
        if conv: break
    return 2*fl

def bal_aug2(W, s=S_DEFAULT):
    Wb = W.mean(0); nrm = np.linalg.norm(Wb)
    if nrm == 0: return W
    u = Wb/nrm; S = np.cov(W.T)
    cu = 1/np.sqrt(u @ np.linalg.solve(S, u))
    return np.vstack([W, -s*cu*u, 2*Wb + s*cu*u])

def joint_stat(kind, V2, th2):
    W = V2 - th2
    return el2(W) if kind == 'jel' else el2(bal_aug2(W))

def el_region_area(kind, V2, cut, log_scale=False):
    """Area of {theta: stat <= cut}: boundary traced along N_RAYS rays from
    the pseudo-value mean, scaled by the pseudo-value covariance; log-scale
    regions are traced in (log a, log b) and mapped back by exp."""
    c = V2.mean(0); L = np.linalg.cholesky(np.cov(V2.T)/V2.shape[0])
    pts = []
    for ang in np.linspace(0, 2*np.pi, N_RAYS, endpoint=False):
        d = L @ np.array([np.cos(ang), np.sin(ang)])
        f = lambda r: joint_stat(kind, V2, c + r*d) - cut
        r_in, r_out = 0.0, 1.0
        while f(r_out) < 0 and r_out < 200:
            r_in, r_out = r_out, r_out*1.6
        if r_out >= 200:
            return np.nan
        r = brentq(f, r_in, r_out, xtol=1e-6)
        pts.append(c + r*d)
    P = np.exp(np.array(pts)) if log_scale else np.array(pts)
    x, y = P[:, 0], P[:, 1]
    return float(0.5*abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

# ══════════════════════════════════════════════════════════════════════
# Interval sets
# ══════════════════════════════════════════════════════════════════════

def wald(th, se, nominal):
    z = norm.ppf(0.5 + nominal/2); return (th - z*se, th + z*se)

def logwald(th, se, nominal):
    z = norm.ppf(0.5 + nominal/2); return (th*np.exp(-z*se/th), th*np.exp(z*se/th))

def logit_wald(psi, se, nominal):
    z = norm.ppf(0.5 + nominal/2); p = float(np.clip(psi, 1e-6, 1-1e-6))
    lg = np.log(p/(1-p)); sl = se/(p*(1-p))
    ex = lambda u: 1/(1 + np.exp(-u))
    return (float(ex(lg - z*sl)), float(ex(lg + z*sl)))

def expit_ci(ci):
    ex = lambda u: 1/(1 + np.exp(-u))
    return (float(ex(ci[0])), float(ex(ci[1]))) if np.isfinite(ci[0]) else ci

def clip01(ci):
    return (max(0.0, ci[0]), min(1.0, ci[1])) if np.isfinite(ci[0]) and np.isfinite(ci[1]) else (np.nan, np.nan)


def par_intervals(p, fit, pv, nominal, timings=None, with_sens=False):
    """All intervals for parameter p in {'a','b'}; returns dict, (rho, raw)."""
    j = 0 if p == 'a' else 1
    th = fit['alpha'] if p == 'a' else fit['beta']
    se = np.sqrt(fit['cov'][j, j]); ses = np.sqrt(fit['cov_sw'][j, j])
    V = pv['pv_a'] if p == 'a' else pv['pv_b']
    VL = pv['pv_la'] if p == 'a' else pv['pv_lb']
    n = pv['n']; out = {}
    def run(name, fn):
        t = time.perf_counter(); out[name] = fn()
        if timings is not None: timings[f't_{name}_{p}'].append(1e3*(time.perf_counter() - t))
    run('na',    lambda: wald(th, se, nominal))
    run('logna', lambda: logwald(th, se, nominal))
    run('sw',    lambda: wald(th, ses, nominal))
    run('logsw', lambda: logwald(th, ses, nominal))
    run('jel',   lambda: el_ci(jel_ratio, V, nominal))
    run('bajel', lambda: el_ci(bajel_ratio, V, nominal))
    run('logjel', lambda: tuple(np.exp(el_ci(jel_ratio, VL, nominal))))
    run('logbajel', lambda: tuple(np.exp(el_ci(bajel_ratio, VL, nominal))))
    Vc, rho, raw = vc_rescale(V, se**2, n)
    run('vcjel', lambda: el_ci(jel_ratio, Vc, nominal))
    if with_sens:
        for s, tag in zip(S_GRID, ['s15', 's25']):
            out[f'bajel_{tag}'] = el_ci(BAJEL_BY_S[s], V, nominal)
            out[f'logbajel_{tag}'] = tuple(np.exp(el_ci(BAJEL_BY_S[s], VL, nominal)))
        for fl, tag in zip(FLOOR_GRID, ['f01', 'f05']):
            out[f'vcjel_{tag}'] = el_ci(jel_ratio, vc_rescale(V, se**2, n, fl)[0], nominal)
    return out, (rho, raw)


def surv_intervals(fit, pv, sv, t0, nominal, timings=None, with_sens=False, tag=''):
    a, b, n = fit['alpha'], fit['beta'], pv['n']
    g = grad_sf(a, b, t0)
    var_m = float(g @ fit['cov'] @ g); var_s = float(g @ fit['cov_sw'] @ g)
    out = {}
    def run(name, fn):
        t = time.perf_counter(); out[name] = fn()
        if timings is not None: timings[f't_{name}_{tag}'].append(1e3*(time.perf_counter() - t))
    run('na', lambda: logit_wald(sv['psi'], np.sqrt(max(var_m, 0)), nominal))
    run('sw', lambda: logit_wald(sv['psi'], np.sqrt(max(var_s, 0)), nominal))
    run('jel', lambda: clip01(el_ci(jel_ratio, sv['V'], nominal)))
    Vc, rho, raw = vc_rescale(sv['V'], var_m, n)
    run('vcjel', lambda: clip01(el_ci(jel_ratio, Vc, nominal)))
    run('bajel', lambda: clip01(el_ci(bajel_ratio, sv['V'], nominal)))
    run('logitjel', lambda: expit_ci(el_ci(jel_ratio, sv['VL'], nominal)))
    run('logitbajel', lambda: expit_ci(el_ci(bajel_ratio, sv['VL'], nominal)))
    lw = sv['ll_lower']; var_ll = sv['ll_dh']**2*var_m
    run('lljel', lambda: ll_back(el_ci(jel_ratio, sv['VLL'], nominal), lw))
    run('llbajel', lambda: ll_back(el_ci(bajel_ratio, sv['VLL'], nominal), lw))
    Vll, rho_ll, raw_ll = vc_rescale(sv['VLL'], var_ll, n)
    run('llvcjel', lambda: ll_back(el_ci(jel_ratio, Vll, nominal), lw))
    run('llvcbajel', lambda: ll_back(el_ci(bajel_ratio, Vll, nominal), lw))
    out['_rho_ll'] = (rho_ll, raw_ll)
    if with_sens:
        for fl, tg in zip(FLOOR_GRID, ['f01', 'f05']):
            out[f'vcjel_{tg}'] = clip01(el_ci(jel_ratio, vc_rescale(sv['V'], var_m, n, fl)[0], nominal))
    return out, (rho, raw), var_m

# ══════════════════════════════════════════════════════════════════════
# Designs
# ══════════════════════════════════════════════════════════════════════

def design_truth(d):
    """(alpha_t, beta_t, generator).  Misspecified designs: pseudo-true
    QTEG parameter (KL projection), log a - digamma(a) = log E X - E log X,
    b = a / E X, with X = sqrt(Y), both expectations in closed form."""
    a_t, b_t, gen, sf = design_truth_full(d)
    return a_t, b_t, gen


def design_truth_full(d):
    """As design_truth, plus the actual population survival function
    t -> P_F(Y > t) of the data-generating distribution F."""
    if d['kind'] == 'qteg':
        a_t, b_t = d['alpha'], d['beta']
        gen = lambda n, rng: qteg_sample(a_t, b_t, n, rng)
        sf = lambda t: float(qteg_sf(t, a_t, b_t))
    elif d['kind'] == 'lnorm':
        sx = d['sx']; EX, ElX = np.exp(sx**2/2), 0.0
        a_t = float(solve_alpha(np.log(EX) - ElX)[0]); b_t = a_t/EX
        gen = lambda n, rng: np.exp(rng.normal(0.0, sx, n))**2
        sf = lambda t: float(norm.sf(0.5*np.log(t)/sx))
    elif d['kind'] == 'contam':
        a0, b0, eps, k = d['alpha'], d['beta'], d['eps'], d['shrink']
        EX = (a0/b0)*((1 - eps) + eps/np.sqrt(k))
        ElX = digamma(a0) - np.log(b0) - eps*0.5*np.log(k)
        a_t = float(solve_alpha(np.log(EX) - ElX)[0]); b_t = a_t/EX
        def gen(n, rng):
            y = qteg_sample(a0, b0, n, rng); m = rng.random(n) < eps
            y[m] = y[m]/k; return y
        sf = lambda t: float((1 - eps)*qteg_sf(t, a0, b0) + eps*qteg_sf(k*t, a0, b0))
    elif d['kind'] == 'ggamma':
        # sqrt(Y) = X = G^power, G ~ Gamma(k, 1): generalized gamma, heavier tail than gamma
        kk, pw = d['k'], d['power']
        EX = float(np.exp(gammaln(kk + pw) - gammaln(kk))); ElX = pw*float(digamma(kk))
        a_t = float(solve_alpha(np.log(EX) - ElX)[0]); b_t = a_t/EX
        gen = lambda n, rng: rng.gamma(kk, 1.0, n)**(2*pw)
        sf = lambda t: float(gammaincc(kk, np.sqrt(t)**(1/pw)))
    else:
        raise ValueError(d['kind'])
    return a_t, b_t, gen, sf

def design_label(d):
    if d['kind'] == 'qteg':
        return f"QTEG(alpha={d['alpha']}, beta={d['beta']})"
    if d['kind'] == 'lnorm':
        return f"sqrt(Y) ~ lognormal(0, {d['sx']:.4f}) [misspecified]"
    if d['kind'] == 'ggamma':
        return f"sqrt(Y) = G^{d['power']:g}, G ~ Gamma({d['k']:g}, 1) [misspecified]"
    if d['shrink'] < 1:
        return f"QTEG({d['alpha']},{d['beta']}) + {int(100*d['eps'])}% obs x {1/d['shrink']:g} [misspecified]"
    return f"QTEG({d['alpha']},{d['beta']}) + {int(100*d['eps'])}% obs / {d['shrink']:g} [misspecified]"

# ══════════════════════════════════════════════════════════════════════
# Simulation block
# ══════════════════════════════════════════════════════════════════════

def _tag(nom): return f"{int(round(100*nom))}"

def run_block(block_id, n_sim=N_SIM_DEFAULT):
    d, n = block_design(block_id)
    a_t, b_t, gen, sf_pop = design_truth_full(d)
    t0s = {k: qteg_quantile_sf(S, a_t, b_t) for k, S in SURV_LEVELS.items()}
    psi_t = {k: float(qteg_sf(t, a_t, b_t)) for k, t in t0s.items()}
    misspec = d['kind'] != 'qteg'
    psi_pop = {k: sf_pop(t) for k, t in t0s.items()}      # actual P_F(Y > t0)
    meta = dict(block_id=block_id, scenario=d['scenario'], design=design_label(d),
                kind=d['kind'], alpha_t=a_t, beta_t=b_t, n=n, version=VERSION,
                **{f't0_{k}': v for k, v in t0s.items()},
                **{f'psi_true_{k}': v for k, v in psi_t.items()},
                **{f'psi_pop_{k}': v for k, v in psi_pop.items()})
    print(f"\n{'='*72}\nBlock {block_id:02d} | Sc.{d['scenario']} {design_label(d)} | n={n}"
          f"\n target alpha={a_t:.4f} beta={b_t:.4f}  t0: " +
          ", ".join(f"{k}={v:.4f}" for k, v in t0s.items()) + f"  n_sim={n_sim}\n{'='*72}", flush=True)

    C = {}         # accumulators
    def acc(key, v): C[key] = C.get(key, 0.0) + v
    T = {}         # timings
    def tk(k): return T.setdefault(k, [])
    class _TD(dict):
        def __missing__(self, k): return tk(k)
    timings = _TD()

    def score(key, ci, tru, tag):
        lo, hi = ci
        acc(f'n_{key}_{tag}', 1)
        if np.isfinite(lo) and np.isfinite(hi):
            if lo > hi: lo, hi = hi, lo
            acc(f'cp_{key}_{tag}', float(lo <= tru <= hi)); acc(f'al_{key}_{tag}', hi - lo)
        else:
            acc(f'fail_{key}_{tag}', 1)

    # resume
    resume_from = 0
    ppath = os.path.join(RESULTS_DIR, f"block_{block_id:02d}_partial.json")
    if os.path.exists(ppath):
        try:
            ck = json.load(open(ppath))
            if ck.get('version') == VERSION and ck.get('rep_done', 0) > 0:
                C.update(ck['_acc']); [T.__setitem__(k, v) for k, v in ck['_timings'].items()]
                resume_from = ck['rep_done']
                print(f"  *** resuming from rep {resume_from} ***")
        except Exception as e:
            print(f"  WARNING: could not load checkpoint ({e}); starting at 0")

    truth = {'a': a_t, 'b': b_t}; th2 = np.array([a_t, b_t]); lth2 = np.log(th2)
    t_start = time.time()
    for rep in range(resume_from, n_sim):
        rng = np.random.default_rng([BASE_SEED, d['scenario'], n, rep])
        y = gen(n, rng)
        t = time.perf_counter(); fit = qteg_mle(y); tm = 1e3*(time.perf_counter() - t)
        if fit is None:
            acc('n_mle_fail', 1); continue
        t = time.perf_counter(); pv = compute_pseudovalues(y, fit); tl = 1e3*(time.perf_counter() - t)
        acc('n_conv', 1); acc('n_loo_fail', pv['n_loo_fail'])
        tk('t_mle').append(tm); tk('t_loo').append(tl)

        # ---- diagnostics (Table 1, Remark 5.7) ----
        for p, V, VL, est, tru in (('a', pv['pv_a'], pv['pv_la'], fit['alpha'], a_t),
                                   ('b', pv['pv_b'], pv['pv_lb'], fit['beta'], b_t)):
            for lab, W in (('', V), ('log', VL)):
                acc(f'sum_skew_pv{lab}_{p}', float(skew(W))); acc(f'sum_kurt_pv{lab}_{p}', float(kurtosis(W, fisher=False)))
            for lab, e in (('', est), ('log', np.log(est))):
                acc(f'm1_est{lab}_{p}', e); acc(f'm2_est{lab}_{p}', e**2); acc(f'm3_est{lab}_{p}', e**3)
            Tz = np.sqrt(n)*(V.mean() - tru)/V.std(ddof=1)
            TzL = np.sqrt(n)*(VL.mean() - np.log(tru))/VL.std(ddof=1)
            acc(f'tlo_{p}', float(Tz < -1.959964)); acc(f'thi_{p}', float(Tz > 1.959964))
            acc(f'tlo_log_{p}', float(TzL < -1.959964)); acc(f'thi_log_{p}', float(TzL > 1.959964))

        # ---- parameters ----
        for nom in NOMINALS:
            tag = _tag(nom); timed = (nom == TIMING_NOMINAL); sens = (nom == SENS_NOMINAL)
            for p in ('a', 'b'):
                cis, (rho, raw) = par_intervals(p, fit, pv, nom, timings if timed else None, sens)
                for m, ci in cis.items():
                    score(f'{m}_{p}', ci, truth[p], tag)
                if timed:
                    acc(f'sum_rho_{p}', rho); acc(f'sum_n1mrho_{p}', n*(1 - rho))
                    for fl in [FLOOR_DEFAULT] + FLOOR_GRID:
                        acc(f'floorhit_{int(round(10*fl)):02d}_{p}', float(raw < fl))

        # ---- survival at three time points ----
        for k, t0 in t0s.items():
            t = time.perf_counter(); sv = surv_pseudovalues(pv, t0)
            tk(f't_spv_{k}').append(1e3*(time.perf_counter() - t))
            acc(f'sum_skew_pv_{k}', float(skew(sv['V']))); acc(f'sum_kurt_pv_{k}', float(kurtosis(sv['V'], fisher=False)))
            acc(f'sum_skew_pvlogit_{k}', float(skew(sv['VL']))); acc(f'sum_skew_pvll_{k}', float(skew(sv['VLL'])))
            acc(f'sum_kurt_pvll_{k}', float(kurtosis(sv['VLL'], fisher=False)))
            for nom in NOMINALS:
                tag = _tag(nom); timed = (nom == TIMING_NOMINAL) and k == 's'
                cis, (rho, raw), _ = surv_intervals(fit, pv, sv, t0, nom, timings if timed else None,
                                                    with_sens=(nom == SENS_NOMINAL and k == 's'), tag=k)
                rho_ll, raw_ll = cis.pop('_rho_ll')
                for m, ci in cis.items():
                    score(f'{m}_{k}', ci, psi_t[k], tag)
                    if misspec and m in SURV_METHODS:   # actual population survival P_F(Y > t0)
                        score(f'{m}_{k}_pop', ci, psi_pop[k], tag)
                if nom == TIMING_NOMINAL:
                    acc(f'sum_rho_{k}', rho); acc(f'sum_n1mrho_{k}', n*(1 - rho))
                    acc(f'sum_rho_ll_{k}', rho_ll); acc(f'floorhit_03_ll_{k}', float(raw_ll < FLOOR_DEFAULT))
                    for fl in [FLOOR_DEFAULT] + FLOOR_GRID:
                        acc(f'floorhit_{int(round(10*fl)):02d}_{k}', float(raw < fl))

        # ---- joint region: coverage (all reps) and area (first N_AREA) ----
        V2 = np.column_stack([pv['pv_a'], pv['pv_b']]); VL2 = np.column_stack([pv['pv_la'], pv['pv_lb']])
        th_hat = np.array([fit['alpha'], fit['beta']]); dlt = th_hat - th2
        q_na = float(dlt @ np.linalg.solve(fit['cov'], dlt)); q_sw = float(dlt @ np.linalg.solve(fit['cov_sw'], dlt))
        st = dict(na=q_na, sw=q_sw, jel=joint_stat('jel', V2, th2),
                  bajel=joint_stat('bajel', V2, th2), logbajel=joint_stat('bajel', VL2, lth2))
        do_area = rep < N_AREA
        for nom in NOMINALS:
            tag = _tag(nom); cut = chi2.ppf(nom, 2)
            for m in JOINT_METHODS:
                acc(f'n_{m}_joint_{tag}', 1); acc(f'cp_{m}_joint_{tag}', float(st[m] <= cut))
            acc(f'al_na_joint_{tag}', np.pi*cut*np.sqrt(np.linalg.det(fit['cov'])))
            acc(f'al_sw_joint_{tag}', np.pi*cut*np.sqrt(np.linalg.det(fit['cov_sw'])))
        if do_area:
            cut = chi2.ppf(0.95, 2); acc('n_area', 1)
            t = time.perf_counter()
            ar = dict(na=np.pi*cut*np.sqrt(np.linalg.det(fit['cov'])),
                      sw=np.pi*cut*np.sqrt(np.linalg.det(fit['cov_sw'])),
                      jel=el_region_area('jel', V2, cut), bajel=el_region_area('bajel', V2, cut),
                      logbajel=el_region_area('bajel', VL2, cut, log_scale=True))
            tk('t_area').append(1e3*(time.perf_counter() - t))
            for m, v in ar.items():
                if np.isfinite(v):
                    acc(f'area_{m}', v); acc(f'n_area_{m}', 1)
                    # moments for the Monte Carlo SE of the ratio area_m / area_na
                    acc(f'area2_{m}', v*v); acc(f'areana_{m}', ar['na']); acc(f'areana2_{m}', ar['na']**2)
                    acc(f'areaxna_{m}', v*ar['na'])

        if (rep + 1) % CHECKPOINT_EVERY == 0:
            el = time.time() - t_start; rate = el/(rep + 1 - resume_from)
            nc = max(C['n_conv'], 1)
            g = lambda k: 100*C.get(f'cp_{k}_95', 0)/max(C.get(f'n_{k}_95', 1), 1)
            print(f"  rep {rep+1:>5}/{n_sim}  {el:6.0f}s elapsed, ~{rate*(n_sim-rep-1):6.0f}s left | "
                  f"CP95 a: NA={g('na_a'):.1f} logNA={g('logna_a'):.1f} SW={g('sw_a'):.1f} "
                  f"JEL={g('jel_a'):.1f} logBAJEL={g('logbajel_a'):.1f} | S: NA={g('na_s'):.1f} VC={g('vcjel_s'):.1f}",
                  flush=True)
            _save(block_id, meta, C, T, rep + 1, n_sim, partial=True)

    res = _save(block_id, meta, C, T, n_sim, n_sim, partial=False)
    print(f"--- block {block_id:02d} done in {time.time()-t_start:.0f}s; conv={int(C.get('n_conv',0))}"
          f", LOO fallbacks={int(C.get('n_loo_fail',0))}")
    return res


def _save(block_id, meta, C, T, rep_done, n_sim, partial):
    if partial:
        out = {**meta, 'status': 'partial', 'rep_done': rep_done, 'n_sim': n_sim,
               '_acc': C, '_timings': T, 'timestamp': datetime.now().isoformat()}
        fn = os.path.join(RESULTS_DIR, f"block_{block_id:02d}_partial.json")
        tmp = fn + '.tmp'; json.dump(out, open(tmp, 'w')); os.replace(tmp, fn)
        return out
    out = {**meta, 'status': 'complete', 'n_sim': n_sim, 'acc': C,
           'timing': {k: dict(median_ms=float(np.median(v)), q1_ms=float(np.percentile(v, 25)),
                              q3_ms=float(np.percentile(v, 75)), n=len(v)) for k, v in T.items() if len(v)},
           'timestamp': datetime.now().isoformat()}
    json.dump(out, open(os.path.join(RESULTS_DIR, f"block_{block_id:02d}.json"), 'w'), indent=1)
    p = os.path.join(RESULTS_DIR, f"block_{block_id:02d}_partial.json")
    if os.path.exists(p): os.remove(p)
    return out

# ══════════════════════════════════════════════════════════════════════
# Merge
# ══════════════════════════════════════════════════════════════════════

def summarise_block(b):
    """One row per nominal level: cp_/al_/fail_ columns + block diagnostics."""
    C = b['acc']; nc = max(C.get('n_conv', 0), 1)
    base = {k: b[k] for k in b if k not in ('acc', 'timing', 'status', 'timestamp')}
    base['n_conv'] = int(C.get('n_conv', 0)); base['n_loo_fail'] = int(C.get('n_loo_fail', 0))
    diag = {}
    for k, v in C.items():
        if k.startswith(('sum_skew', 'sum_kurt', 'sum_rho', 'sum_n1mrho')):
            diag['mean_' + k[4:]] = v/nc
        elif k.startswith(('floorhit_', 'tlo', 'thi')):
            diag['pct_' + k] = 100*v/nc
    for p in ('a', 'b'):
        for lab in ('', 'log'):
            m1, m2, m3 = (C[f'm{i}_est{lab}_{p}']/nc for i in (1, 2, 3))
            var = m2 - m1**2
            diag[f'skew_est{lab}_{p}'] = (m3 - 3*m1*m2 + 2*m1**3)/var**1.5 if var > 0 else np.nan
            diag[f'sd_est{lab}_{p}'] = np.sqrt(var) if var > 0 else np.nan
    na = max(C.get('n_area', 0), 1)
    for m in JOINT_METHODS:
        if f'area_{m}' in C:
            diag[f'area95_{m}_joint'] = C[f'area_{m}']/max(C.get(f'n_area_{m}', 1), 1)
            diag[f'areafail_{m}_joint'] = int(na - C.get(f'n_area_{m}', 0))
            N = C.get(f'n_area_{m}', 0)
            if N > 1 and f'area2_{m}' in C:      # ratio of means and its delta-method MC SE
                mu1, mu2 = C[f'area_{m}']/N, C[f'areana_{m}']/N
                v11 = (C[f'area2_{m}']/N - mu1**2)*N/(N - 1); v22 = (C[f'areana2_{m}']/N - mu2**2)*N/(N - 1)
                v12 = (C[f'areaxna_{m}']/N - mu1*mu2)*N/(N - 1)
                diag[f'arearatio_{m}_joint'] = mu1/mu2
                diag[f'arearatio_se_{m}_joint'] = float(np.sqrt(max(v11/mu2**2 - 2*mu1*v12/mu2**3 + mu1**2*v22/mu2**4, 0)/N))
    diag['n_area'] = int(C.get('n_area', 0))
    rows = []
    for nom in NOMINALS:
        tag = _tag(nom); r = {**base, **diag, 'nominal': nom}
        for k in C:
            if k.startswith('n_') and k.endswith('_' + tag):
                key = k[2:-(len(tag)+1)]
                tot = C[k]; fail = C.get(f'fail_{key}_{tag}', 0); ok = max(tot - fail, 1)
                r[f'cp_{key}'] = 100*C.get(f'cp_{key}_{tag}', 0)/ok
                if f'al_{key}_{tag}' in C:
                    r[f'al_{key}'] = C[f'al_{key}_{tag}']/(ok if not key.endswith('joint') else tot)
                r[f'fail_{key}'] = int(fail)
        rows.append(r)
    return rows


def merge_results():
    blocks, missing = [], []
    for i in range(N_BLOCKS):
        fn = os.path.join(RESULTS_DIR, f"block_{i:02d}.json")
        if os.path.exists(fn):
            b = json.load(open(fn))
            if b.get('status') == 'complete': blocks.append(b); continue
        missing.append(i)
    print(f"complete blocks: {len(blocks)}/{N_BLOCKS}" + (f"; missing {missing}" if missing else ""))
    rows = [r for b in blocks for r in summarise_block(b)]
    rows.sort(key=lambda r: (r['scenario'], r['nominal'], r['n']))
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        out = os.path.join(RESULTS_DIR, 'QTEG_JEL_v10_results.csv')
        with open(out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys, restval=''); w.writeheader(); w.writerows(rows)
        print(f"results -> {out} ({len(rows)} rows, {len(keys)} columns)")
    # timing: total median ms per 95% interval (shared stages + own stage)
    trows = []
    for b in sorted(blocks, key=lambda x: (x['scenario'], x['n'])):
        Tm = b['timing']; med = lambda k: Tm[k]['median_ms'] if k in Tm else np.nan
        for target, p in (('alpha', 'a'), ('beta', 'b'), ('S(t0)', 's')):
            r = dict(scenario=b['scenario'], n=b['n'], target=target,
                     shared_mle_ms=med('t_mle'), shared_loo_ms=med('t_loo'))
            if p == 's':
                wald_m = ['na', 'sw']; el_m = [m for m in SURV_METHODS if m not in wald_m]
                for m in wald_m: r[f'{m}_ms'] = med('t_mle') + med(f't_{m}_s')
                for m in el_m: r[f'{m}_ms'] = med('t_mle') + med('t_loo') + med('t_spv_s') + med(f't_{m}_s')
            else:
                wald_m = ['na', 'logna', 'sw', 'logsw']; el_m = [m for m in PAR_METHODS if m not in wald_m]
                for m in wald_m: r[f'{m}_ms'] = med('t_mle') + med(f't_{m}_{p}')
                for m in el_m: r[f'{m}_ms'] = med('t_mle') + med('t_loo') + med(f't_{m}_{p}')
            for m in [k[:-3] for k in list(r) if k.endswith('_ms') and not k.startswith('shared')]:
                r[f'{m}_rel_to_na'] = r[f'{m}_ms']/r['na_ms']
            trows.append(r)
    if trows:
        keys = list(dict.fromkeys(k for r in trows for k in r))
        out = os.path.join(RESULTS_DIR, 'QTEG_JEL_v10_timing.csv')
        with open(out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys, restval=''); w.writeheader(); w.writerows(trows)
        print(f"timing  -> {out}")
    # quick console summary
    for r in rows:
        if r['nominal'] == 0.95:
            print(f"Sc{r['scenario']} n={r['n']:>3} | a: NA {r['cp_na_a']:.1f} logNA {r['cp_logna_a']:.1f} "
                  f"SW {r['cp_sw_a']:.1f} JEL {r['cp_jel_a']:.1f} logBAJEL {r['cp_logbajel_a']:.1f} | "
                  f"S50: NA {r['cp_na_s']:.1f} VC {r['cp_vcjel_s']:.1f} | joint logBAJEL {r['cp_logbajel_joint']:.1f}")

# ══════════════════════════════════════════════════════════════════════
# Real data
# ══════════════════════════════════════════════════════════════════════

import re as _re
def _parse(raw): return np.array([float(x) for x in _re.findall(r'\d+\.?\d*', raw)])

DATASETS = {
    'DS1: Bladder Cancer (n=128)': _parse(
        "0.08,2.09,3.48,4.87,6.94,8.66,13.11,23.63,0.20,2.23,3.52,4.98,"
        "6.97,9.02,13.29,0.40,2.26,3.57,5.06,7.09,9.22,13.80,25.74,0.50,"
        "2.46,3.64,5.09,7.26,9.47,14.24,25.82,0.51,2.54,3.70,5.17,7.28,"
        "9.74,14.76,26.31,0.81,2.62,3.82,5.32,7.32,10.06,14.77,32.15,2.64,"
        "11.79,18.10,1.46,4.40,5.85,8.26,11.98,19.13,1.76,3.25,4.50,6.25,"
        "8.37,12.02,2.02,3.31,4.51,6.54,8.53,12.03,20.28,2.02,3.36,6.76,"
        "12.07,21.73,2.0,3.36,6.93,8.65,12.63,22.69,3.88,5.32,7.39,10.34,"
        "14.83,34.26,0.90,2.69,4.18,5.34,7.59,10.66,15.96,36.66,1.05,2.69,"
        "4.23,5.41,7.62,10.75,16.62,43.01,1.19,2.75,4.26,5.41,7.63,17.12,"
        "46.12,1.26,2.83,4.33,5.49,7.66,11.25,17.14,79.05,1.35,2.87,5.62,"
        "7.87,11.64,17.36,1.40,3.02,4.34,5.71,7.93"),
    'DS2: Boeing 720 (n=213)': _parse(
        "194,413,90,74,55,23,97,50,359,50,130,487,102,15,14,10,57,320,261,"
        "51,44,9,254,493,18,209,41,58,60,48,56,87,11,102,12,5,100,14,29,"
        "37,186,29,104,7,4,72,270,283,7,57,33,100,61,502,220,120,141,22,"
        "603,35,98,54,181,65,49,12,239,14,18,39,3,12,5,32,9,14,70,47,62,"
        "142,3,104,85,67,169,24,21,246,47,68,15,2,91,59,447,56,29,176,225,"
        "77,197,438,43,134,184,20,386,182,71,80,188,230,152,36,79,59,33,"
        "246,1,79,3,27,201,84,27,21,16,88,130,14,118,44,15,42,106,46,230,"
        "59,153,104,20,206,5,66,34,29,26,35,5,82,5,61,31,118,326,12,54,"
        "36,34,18,25,120,31,22,18,156,11,216,139,67,310,3,46,210,57,76,"
        "14,111,97,62,26,71,39,30,7,44,11,63,23,22,23,14,18,13,34,62,11,"
        "191,14,16,18,130,90,163,208,1,24,70,16,101,52,208,95"),
    'DS3: Malignant Melanoma (n=205)': _parse(
        "6.76,0.65,1.34,2.90,12.08,4.84,5.16,3.22,12.88,7.41,4.19,0.16,3.87,"
        "4.84,2.42,12.56,5.80,7.06,5.48,7.73,13.85,2.34,4.19,4.04,4.84,0.32,"
        "8.54,2.58,3.56,3.54,0.97,4.83,1.62,6.44,14.66,2.58,3.87,3.54,1.34,"
        "2.24,3.87,3.54,17.42,1.29,3.22,1.29,4.51,8.38,1.94,0.16,2.58,1.29,"
        "0.16,1.62,1.29,2.10,0.32,0.81,1.13,5.16,1.62,1.37,0.24,0.81,1.29,"
        "1.29,0.97,1.13,5.80,1.29,0.48,1.62,2.26,0.58,0.97,2.58,0.81,3.54,"
        "0.97,1.78,1.94,1.29,3.22,1.53,1.29,1.62,1.62,0.32,4.84,1.29,0.97,"
        "3.06,3.54,1.62,2.58,1.94,0.81,7.73,0.97,12.88,2.58,4.09,0.64,0.97,"
        "3.22,1.62,3.87,0.32,0.32,3.22,2.26,3.06,2.58,0.65,1.13,0.81,0.97,"
        "1.76,1.94,0.65,0.97,5.64,9.66,0.10,5.48,2.26,4.83,0.97,0.97,5.16,"
        "0.81,2.90,3.87,1.94,0.16,0.64,2.26,1.45,4.82,1.29,7.89,0.81,3.54,"
        "1.29,0.64,3.22,1.45,0.48,1.94,0.16,0.16,1.29,1.94,3.54,0.81,0.65,"
        "7.09,0.16,1.62,1.62,1.29,6.12,0.48,0.64,3.22,1.94,2.58,2.58,0.81,"
        "0.81,3.22,0.32,3.22,2.74,4.84,1.62,0.65,1.45,0.65,1.29,1.62,3.54,"
        "3.22,0.65,1.03,7.09,1.29,0.65,1.78,12.24,8.06,0.81,2.10,3.87,0.65,"
        "1.94,0.65,2.10,1.94,1.13,7.06,6.12,0.48,2.26,2.90"),
    'DS4: Guinea Pig Survival (n=72)': _parse(
        "0.1,0.33,0.44,0.56,0.59,0.72,0.74,0.77,0.92,0.93,0.96,1.0,"
        "1.0,1.02,1.05,1.07,1.07,1.08,1.08,1.09,1.12,1.13,1.15,1.16,"
        "1.2,1.21,1.22,1.22,1.24,1.3,1.34,1.36,1.39,1.44,1.46,1.53,"
        "1.59,1.6,1.63,1.68,1.71,1.72,1.76,1.83,1.95,1.96,1.97,2.02,"
        "2.13,2.15,2.16,2.22,2.3,2.31,2.4,2.45,2.51,2.53,2.54,2.54,"
        "2.78,2.93,3.27,3.42,3.47,3.61,4.02,4.32,4.58,5.55,6.0,9.4"),
}
DATASET_T0 = {'DS1: Bladder Cancer (n=128)': 4.0, 'DS2: Boeing 720 (n=213)': 50.0,
              'DS3: Malignant Melanoma (n=205)': 1.5, 'DS4: Guinea Pig Survival (n=72)': 1.5}
N_BOOT = 10000
BOOT_SEED = 20261028


def ad_stat(u):
    u = np.sort(np.clip(u, 1e-15, 1 - 1e-15), axis=-1); n = u.shape[-1]
    i = np.arange(1, n + 1)
    return -n - np.mean((2*i - 1)*(np.log(u) + np.log(1 - u[..., ::-1])), axis=-1)


def bootstrap_gof(y, fit, B=N_BOOT, seed=BOOT_SEED):
    """Parametric bootstrap p-values under the fitted QTEG:
       U_min = F(y_(1); theta-hat) (small = too many tiny observations),
       Anderson-Darling A^2 (large = poor fit).  Each bootstrap sample is
       refitted (vectorised MLE)."""
    n = len(y); rng = np.random.default_rng(seed)
    a, b = fit['alpha'], fit['beta']
    u_obs = 1 - qteg_sf(np.min(y), a, b)
    ad_obs = float(ad_stat(1 - qteg_sf(y, a, b)))
    X = rng.gamma(a, 1/b, size=(B, n)); Ys = X**2
    s = np.log(X.mean(1)) - np.log(X).mean(1)
    ab = solve_alpha(s); bb = ab/X.mean(1)
    U = 1 - gammaincc(ab[:, None], bb[:, None]*X)
    u_min = U.min(1); ad = ad_stat(U)
    return dict(u_min_obs=float(u_obs), p_min=float((1 + np.sum(u_min <= u_obs))/(B + 1)),
                ad_obs=ad_obs, p_ad=float((1 + np.sum(ad >= ad_obs))/(B + 1)), B=B)


def real_data_all(y, t0s, nominal):
    fit = qteg_mle(y); pv = compute_pseudovalues(y, fit); n = len(y)
    ci_a, _ = par_intervals('a', fit, pv, nominal)
    ci_b, _ = par_intervals('b', fit, pv, nominal)
    surv = {}
    for lab, t0 in t0s.items():
        sv = surv_pseudovalues(pv, t0)
        cis, (rho, raw), var_m = surv_intervals(fit, pv, sv, t0, nominal)
        rho_ll = cis.pop('_rho_ll')[0]
        surv[lab] = dict(t0=t0, psi_hat=sv['psi'], rho=rho, rho_ll=rho_ll,
                         ll_tail='lower' if sv['ll_lower'] else 'upper', **cis)
    sj_a = pv['pv_a'].std(ddof=1)/np.sqrt(n); sj_b = pv['pv_b'].std(ddof=1)/np.sqrt(n)
    diag = dict(se_jack_alpha=sj_a, se_jack_beta=sj_b,
                se_sw_alpha=float(np.sqrt(fit['cov_sw'][0, 0])), se_sw_beta=float(np.sqrt(fit['cov_sw'][1, 1])),
                se_ratio_alpha=sj_a/fit['se_alpha'], se_ratio_beta=sj_b/fit['se_beta'],
                min_y=float(y.min()), pv_alpha_at_min_y=float(pv['pv_a'][np.argmin(y)]),
                pv_alpha_median=float(np.median(pv['pv_a'])),
                p_model_le_min_y=float(1 - qteg_sf(y.min(), fit['alpha'], fit['beta'])),
                skew_pv_alpha=float(skew(pv['pv_a'])), kurt_pv_alpha=float(kurtosis(pv['pv_a'], fisher=False)))
    return dict(fit={k: v for k, v in fit.items() if k not in ('cov', 'cov_sw')},
                cov=fit['cov'], cov_sw=fit['cov_sw'], ci_alpha=ci_a, ci_beta=ci_b,
                survival=surv, diagnostics=diag)


def run_real_data(nominal=0.95):
    out = {}
    for name, y in DATASETS.items():
        fit0 = qteg_mle(y)
        t0s = {'t0': DATASET_T0[name]}
        for k, S in SURV_LEVELS.items():       # fitted-model quantiles S = 0.9, 0.5, 0.1
            t0s[f'fitted_{k}'] = qteg_quantile_sf(S, fit0['alpha'], fit0['beta'])
        print(f"\n{'-'*72}\n{name}\n{'-'*72}", flush=True)
        r = real_data_all(y, t0s, nominal)
        r['gof'] = bootstrap_gof(y, fit0)
        k = int(np.argmin(y)); yd = np.delete(y, k)
        rd = real_data_all(yd, t0s, nominal)
        r['drop_min'] = dict(dropped_y=float(y[k]), alpha_hat=rd['fit']['alpha'], beta_hat=rd['fit']['beta'],
                             se_alpha=rd['fit']['se_alpha'], se_ratio_alpha=rd['diagnostics']['se_ratio_alpha'],
                             ci_alpha=rd['ci_alpha'], ci_beta=rd['ci_beta'], survival=rd['survival'],
                             gof=bootstrap_gof(yd, qteg_mle(yd)))
        f = r['fit']
        print(f"  alpha={f['alpha']:.4f} (SE {f['se_alpha']:.4f})  beta={f['beta']:.4f} (SE {f['se_beta']:.4f})")
        for m, ci in r['ci_alpha'].items(): print(f"    alpha {m:9s} ({ci[0]:.3f}, {ci[1]:.3f})")
        print(f"  GOF: U_min={r['gof']['u_min_obs']:.2e} p_min={r['gof']['p_min']:.4f}  "
              f"AD={r['gof']['ad_obs']:.3f} p_AD={r['gof']['p_ad']:.4f}")
        print(f"  drop-min: alpha={r['drop_min']['alpha_hat']:.3f} SE ratio={r['drop_min']['se_ratio_alpha']:.2f}"
              f"  p_AD={r['drop_min']['gof']['p_ad']:.4f}")
        out[name] = r
    def ser(o):
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, dict): return {k: ser(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [ser(v) for v in o]
        return o
    fn = os.path.join(RESULTS_DIR, 'QTEG_JEL_v10_realdata.json')
    json.dump(ser(out), open(fn, 'w'), indent=1)
    print(f"\nreal-data results -> {fn}")
    return out

# ══════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='QTEG JEL simulation (v10)')
    ap.add_argument('--block', type=int); ap.add_argument('--n_sim', type=int, default=N_SIM_DEFAULT)
    ap.add_argument('--merge', action='store_true'); ap.add_argument('--realdata', action='store_true')
    ap.add_argument('--test', action='store_true'); ap.add_argument('--list', action='store_true')
    ap.add_argument('--n_area', type=int, default=N_AREA, help='replications with EL joint-region areas')
    ap.add_argument('--n_rays', type=int, default=N_RAYS, help='boundary points per EL region')
    a = ap.parse_args()
    N_AREA = a.n_area; N_RAYS = a.n_rays
    if a.list:
        for i in range(N_BLOCKS):
            d, n = block_design(i); print(f"{i:2d}: Sc.{d['scenario']} {design_label(d)}  n={n}")
    elif a.test:
        RESULTS_DIR = os.path.join(BASE_DIR, 'results_test'); os.makedirs(RESULTS_DIR, exist_ok=True)
        N_AREA = 10
        run_block(30, n_sim=20); run_block(N_BLOCKS - 1, n_sim=20)
        print("\nTEST OK")
    elif a.merge:
        merge_results()
    elif a.realdata:
        run_real_data()
    elif a.block is not None:
        run_block(a.block, n_sim=a.n_sim)
    else:
        ap.print_help()
