"""Interval score and one-sided miss rates for the paper's 95% intervals (v11).
Same datasets as the main study (seeds [BASE_SEED, scenario, n, rep]).
Usage: python QTEG_JEL_iscore_v11.py --block B [--nsim N]   (blocks 0-65: 11 designs x 6 n)"""
import argparse, json, os, time, warnings
import numpy as np
import QTEG_JEL_Arctic_v10 as Q
warnings.filterwarnings('ignore')
NOM = 0.95; DELTA = 1 - NOM
OUT = os.environ.get('QTEG_IS_RESULTS', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results'))

def iscore(lo, hi, th):
    if not (np.isfinite(lo) and np.isfinite(hi)): return np.nan, 0, 0
    if lo > hi: lo, hi = hi, lo
    s = (hi - lo) + (2/DELTA)*(lo - th)*(th < lo) + (2/DELTA)*(th - hi)*(th > hi)
    return s, int(th < lo), int(th > hi)

def run(block, nsim):
    d, n = Q.block_design(block)
    a_t, b_t, gen, sf_pop = Q.design_truth_full(d)
    t0s = {k: Q.qteg_quantile_sf(S, a_t, b_t) for k, S in Q.SURV_LEVELS.items()}
    tru = {'a': a_t, 'b': b_t, **{k: float(Q.qteg_sf(t, a_t, b_t)) for k, t in t0s.items()}}
    pop = {k: float(sf_pop(t)) for k, t in t0s.items()}
    acc = {}
    def add(key, ci, th):
        s, lo_miss, hi_miss = iscore(ci[0], ci[1], th)
        a = acc.setdefault(key, [0, 0.0, 0, 0, 0])      # n, sum IS, miss_low(theta<L), miss_high, fail
        if np.isnan(s): a[4] += 1; return
        a[0] += 1; a[1] += s; a[2] += lo_miss; a[3] += hi_miss
    t_start = time.time()
    for rep in range(nsim):
        rng = np.random.default_rng([Q.BASE_SEED, d['scenario'], n, rep])
        y = gen(n, rng); fit = Q.qteg_mle(y)
        if fit is None: continue
        pv = Q.compute_pseudovalues(y, fit)
        for p in ('a', 'b'):
            cis, _ = Q.par_intervals(p, fit, pv, NOM)
            for m, ci in cis.items(): add(f'{m}|{p}', ci, tru[p])
        for k, t0 in t0s.items():
            sv = Q.surv_pseudovalues(pv, t0)
            cis, _, _ = Q.surv_intervals(fit, pv, sv, t0, NOM)
            for m, ci in cis.items():
                if m.startswith('_'): continue
                add(f'{m}|{k}', ci, tru[k])
                if d['kind'] != 'qteg': add(f'{m}|{k}_pop', ci, pop[k])
        if (rep + 1) % 1000 == 0:
            print(f'  rep {rep+1}/{nsim}  {(time.time()-t_start)/60:.1f} min', flush=True)
    rows = [dict(scenario=d['scenario'], n=n, method=k.split('|')[0], target=k.split('|')[1], N=v[0],
                 mean_is=v[1]/max(v[0], 1), miss_low=100*v[2]/max(v[0], 1), miss_high=100*v[3]/max(v[0], 1),
                 fail=v[4]) for k, v in acc.items()]
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(block=block, scenario=d['scenario'], n=n, nsim=nsim, seconds=time.time()-t_start, rows=rows),
              open(os.path.join(OUT, f'is_block_{block:02d}.json'), 'w'))
    print(f'Block {block:02d} Sc.{d["scenario"]} n={n} done in {(time.time()-t_start)/60:.1f} min')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--block', type=int, required=True)
    ap.add_argument('--nsim', type=int, default=5000); a = ap.parse_args()
    run(a.block, a.nsim)
