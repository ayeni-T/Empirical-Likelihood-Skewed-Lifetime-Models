"""
QTEG_JEL_sens_ll_v9.py
===========================================================================
Tuning-constant sensitivity of the tail-matched log-log survival intervals
(companion to QTEG_JEL_Arctic_v9.py; same designs, seeds and datasets).

At the 95% level and S(t0) = 0.9, 0.5, 0.1, for every block:
  LL-BAJEL    with s = 1.5, 1.9, 2.5
  LL-VCBAJEL  with s = 1.5, 1.9, 2.5   (VCJEL floor 0.3)
  LL-VCJEL    with floor 0.1, 0.3, 0.5
plus NA for the relative lengths.  The s = 1.9 / floor 0.3 entries repeat the
main run and serve as a check that the two runs use the same datasets.

Usage
  python QTEG_JEL_sens_ll_v9.py --test        # quick check
  python QTEG_JEL_sens_ll_v9.py --block 7     # one block (SLURM task)
  python QTEG_JEL_sens_ll_v9.py --merge       # -> results/QTEG_JEL_v9_sens_ll.csv
"""
import os, sys, json, csv, time, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import QTEG_JEL_Arctic_v9 as Q

NOMINAL = 0.95
S_VALUES = [1.5, 1.9, 2.5]
FLOORS = [0.1, 0.3, 0.5]
OUT_DIR = os.path.join(Q.RESULTS_DIR, 'sens_ll')


def methods(fit, pv, sv, t0):
    n = pv['n']; lw = sv['ll_lower']
    g = Q.grad_sf(fit['alpha'], fit['beta'], t0); var_m = float(g @ fit['cov'] @ g)
    var_ll = sv['ll_dh']**2*var_m
    out = {'na': Q.logit_wald(sv['psi'], np.sqrt(max(var_m, 0)), NOMINAL)}
    Vc = Q.vc_rescale(sv['VLL'], var_ll, n)[0]
    for s in S_VALUES:
        tg = f's{int(round(10*s))}'
        out[f'llbajel_{tg}'] = Q.ll_back(Q.el_ci(Q.BAJEL_BY_S[s], sv['VLL'], NOMINAL), lw)
        out[f'llvcbajel_{tg}'] = Q.ll_back(Q.el_ci(Q.BAJEL_BY_S[s], Vc, NOMINAL), lw)
    for fl in FLOORS:
        tg = f'f{int(round(10*fl)):02d}'
        out[f'llvcjel_{tg}'] = Q.ll_back(Q.el_ci(Q.jel_ratio, Q.vc_rescale(sv['VLL'], var_ll, n, fl)[0], NOMINAL), lw)
    return out


def run_block(block_id, n_sim=Q.N_SIM_DEFAULT):
    os.makedirs(OUT_DIR, exist_ok=True)
    d, n = Q.block_design(block_id); a_t, b_t, gen = Q.design_truth(d)
    t0s = {k: Q.qteg_quantile_sf(S, a_t, b_t) for k, S in Q.SURV_LEVELS.items()}
    psi_t = {k: float(Q.qteg_sf(t, a_t, b_t)) for k, t in t0s.items()}
    print(f"Block {block_id:02d} | Sc.{d['scenario']} {Q.design_label(d)} | n={n} | n_sim={n_sim}", flush=True)
    C = {}; acc = lambda k, v: C.__setitem__(k, C.get(k, 0.0) + v); t_start = time.time()
    for rep in range(n_sim):
        y = gen(n, np.random.default_rng([Q.BASE_SEED, d['scenario'], n, rep]))
        fit = Q.qteg_mle(y)
        if fit is None: continue
        pv = Q.compute_pseudovalues(y, fit); acc('n_conv', 1)
        for k, t0 in t0s.items():
            sv = Q.surv_pseudovalues(pv, t0)
            for m, (lo, hi) in methods(fit, pv, sv, t0).items():
                key = f'{m}_{k}'; acc(f'n_{key}', 1)
                if np.isfinite(lo) and np.isfinite(hi):
                    acc(f'cp_{key}', float(lo <= psi_t[k] <= hi)); acc(f'al_{key}', hi - lo)
                else:
                    acc(f'fail_{key}', 1)
        if (rep + 1) % 1000 == 0:
            el = time.time() - t_start
            print(f"  rep {rep+1:5d}/{n_sim}  {el:6.0f}s elapsed, ~{el/(rep+1)*(n_sim-rep-1):6.0f}s left", flush=True)
    row = dict(block_id=block_id, scenario=d['scenario'], design=Q.design_label(d), n=n,
               n_sim=n_sim, n_conv=int(C.get('n_conv', 0)))
    for key in sorted(k[2:] for k in C if k.startswith('n_') and k != 'n_conv'):
        ok = max(C[f'n_{key}'] - C.get(f'fail_{key}', 0), 1)
        row[f'cp_{key}'] = 100*C.get(f'cp_{key}', 0)/ok; row[f'al_{key}'] = C.get(f'al_{key}', 0)/ok
        row[f'fail_{key}'] = int(C.get(f'fail_{key}', 0))
    json.dump(dict(row, status='complete'), open(os.path.join(OUT_DIR, f'block_{block_id:02d}.json'), 'w'), indent=1)
    print(f"--- block {block_id:02d} done in {time.time()-t_start:.0f}s", flush=True)


def merge():
    rows, missing = [], []
    for i in range(Q.N_BLOCKS):
        f = os.path.join(OUT_DIR, f'block_{i:02d}.json')
        if os.path.exists(f): rows.append(json.load(open(f)))
        else: missing.append(i)
    print(f"complete blocks: {len(rows)}/{Q.N_BLOCKS}" + (f"; missing {missing}" if missing else ""))
    if not rows: return
    rows.sort(key=lambda r: (r['scenario'], r['n']))
    keys = list(dict.fromkeys(k for r in rows for k in r if k != 'status'))
    out = os.path.join(Q.RESULTS_DIR, 'QTEG_JEL_v9_sens_ll.csv')
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval='', extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    print(f"sensitivity -> {out}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='LL survival sensitivity (v9)')
    ap.add_argument('--block', type=int); ap.add_argument('--n_sim', type=int, default=Q.N_SIM_DEFAULT)
    ap.add_argument('--test', action='store_true'); ap.add_argument('--merge', action='store_true')
    a = ap.parse_args()
    if a.test:
        OUT_DIR = os.path.join(Q.BASE_DIR, 'results_test', 'sens_ll')
        run_block(6, n_sim=20); run_block(Q.N_BLOCKS - 1, n_sim=20); print("\nTEST OK")
    elif a.merge: merge()
    elif a.block is not None: run_block(a.block, a.n_sim)
    else: ap.print_help()
