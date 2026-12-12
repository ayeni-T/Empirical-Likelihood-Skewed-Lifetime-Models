"""
polygon_check_v10.py
---------------------------------------------------------------------------
Sensitivity of the joint-region areas to the polygon resolution (review item:
"36 boundary points; check with 72 and 144").

For each requested (design, n) cell, the first R replications of the main
simulation (same seeds as QTEG_JEL_Arctic_v10/v9) are refitted and the JEL,
BAJEL and log-BAJEL 95% joint regions are traced with 36, 72 and 144 boundary
points on the SAME datasets.  For each method and resolution the script
reports the ratio of the average EL area to the average NA-ellipse area, and
the relative change of the area against the 144-point polygon.

Usage
  python polygon_check_v10.py                         # Sc.1 and Sc.6, n = 15, 100, R = 500
  python polygon_check_v10.py --cells 1:15 6:100 --reps 200
Output: results/QTEG_JEL_v10_polygon_check.csv
"""
import os, sys, csv, time, argparse
import numpy as np
from scipy.stats import chi2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import QTEG_JEL_Arctic_v10 as Q

RAYS = [36, 72, 144]
METHODS = [('jel', 'jel', False), ('bajel', 'bajel', False), ('logbajel', 'bajel', True)]


def run_cell(sc, n, reps):
    d = [x for x in Q.DESIGNS if x['scenario'] == sc][0]
    gen = Q.design_truth(d)[2]
    cut = chi2.ppf(0.95, 2)
    A = {(m, r): [] for m, _, _ in METHODS for r in RAYS}; NA = []
    t0 = time.time()
    for rep in range(reps):
        y = gen(n, np.random.default_rng([Q.BASE_SEED, sc, n, rep]))
        fit = Q.qteg_mle(y)
        if fit is None: continue
        pv = Q.compute_pseudovalues(y, fit)
        V2 = np.column_stack([pv['pv_a'], pv['pv_b']]); VL2 = np.column_stack([pv['pv_la'], pv['pv_lb']])
        areas = {}
        for r in RAYS:
            Q.N_RAYS = r
            for m, kind, lg in METHODS:
                areas[(m, r)] = Q.el_region_area(kind, VL2 if lg else V2, cut, log_scale=lg)
        if not all(np.isfinite(v) for v in areas.values()):
            continue                                  # keep the same datasets for every resolution
        NA.append(np.pi*cut*np.sqrt(np.linalg.det(fit['cov'])))
        for key, v in areas.items(): A[key].append(v)
        if (rep + 1) % 100 == 0:
            print(f"  Sc.{sc} n={n}: {rep+1}/{reps} ({time.time()-t0:.0f}s)", flush=True)
    rows = []
    na = np.mean(NA)
    for m, _, _ in METHODS:
        ref = np.array(A[(m, 144)])
        for r in RAYS:
            a = np.array(A[(m, r)]); rel = (a - ref)/ref
            rows.append(dict(scenario=sc, n=n, method=m, n_rays=r, reps_used=len(a),
                             area_ratio_to_na=np.mean(a)/na,
                             mean_rel_change_vs_144=100*np.mean(rel), max_abs_rel_change_vs_144=100*np.max(np.abs(rel))))
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--cells', nargs='+', default=['1:15', '1:100', '6:15', '6:100'])
    ap.add_argument('--reps', type=int, default=500)
    ap.add_argument('--out', default=os.path.join(Q.RESULTS_DIR, 'QTEG_JEL_v10_polygon_check.csv'))
    a = ap.parse_args()
    rows = []
    for c in a.cells:
        sc, n = map(int, c.split(':'))
        rows += run_cell(sc, n, a.reps)
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(a.out, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"Sc.{r['scenario']} n={r['n']:3d} {r['method']:8s} rays={r['n_rays']:3d}  "
              f"area/NA={r['area_ratio_to_na']:.3f}  mean change vs 144 = {r['mean_rel_change_vs_144']:+.2f}%  "
              f"max |change| = {r['max_abs_rel_change_vs_144']:.2f}%")
    print(f"-> {a.out}")
