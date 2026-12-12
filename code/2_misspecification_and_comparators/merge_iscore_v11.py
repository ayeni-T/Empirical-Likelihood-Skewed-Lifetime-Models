"""Merge the interval-score blocks of QTEG_JEL_iscore_v11.py.
Reads  <results_dir>/is_block_XX.json  (66 blocks: 11 designs x 6 sample sizes)
Writes <results_dir>/QTEG_JEL_v11_iscore.csv          one row per design, n, method and target
       <results_dir>/QTEG_JEL_v11_iscore_summary.csv  adds CP (%) = 100 - miss_low - miss_high and the
                                                      interval score relative to NA in the same setting
Usage: python merge_iscore_v11.py [results_dir]"""
import glob, json, os, sys
import pandas as pd

R = sys.argv[1] if len(sys.argv) > 1 else 'results'
files = sorted(glob.glob(os.path.join(R, 'is_block_*.json')))
if not files:
    sys.exit(f'no is_block_*.json files in {R}')
rows = []
for f in files:
    with open(f) as fh:
        rows += json.load(fh)['rows']
cols = ['scenario', 'n', 'method', 'target', 'N', 'mean_is', 'miss_low', 'miss_high', 'fail']
raw = pd.DataFrame(rows)[cols].sort_values(['scenario', 'n', 'target', 'method']).reset_index(drop=True)
raw.to_csv(os.path.join(R, 'QTEG_JEL_v11_iscore.csv'), index=False)
s = raw.copy()
s['cp'] = 100 - s.miss_low - s.miss_high
na = s[s.method == 'na'][['scenario', 'n', 'target', 'mean_is']].rename(columns={'mean_is': 'na_is'})
s = s.merge(na, on=['scenario', 'n', 'target'], how='left')
s['is_ratio_to_na'] = s.mean_is / s.na_is
s = s[['scenario', 'n', 'target', 'method', 'N', 'cp', 'miss_low', 'miss_high', 'mean_is', 'is_ratio_to_na', 'fail']]
s.to_csv(os.path.join(R, 'QTEG_JEL_v11_iscore_summary.csv'), index=False)
print(f'{len(files)} blocks merged: {len(raw)} rows -> QTEG_JEL_v11_iscore.csv, QTEG_JEL_v11_iscore_summary.csv')
