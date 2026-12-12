"""Read the SLURM logs and write results/QTEG_JEL_v9_block_cpu.csv
(block, node, CPU model, run time), used by make_tables_v9.py for the timing table.
Run from the v9 folder after all blocks finish:  python extract_block_cpu.py [logs_dir] [results_dir]"""
import re, glob, os, sys, csv
LOGS = sys.argv[1] if len(sys.argv) > 1 else 'logs'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'results'
SAMPLE_SIZES = [15, 20, 30, 50, 100, 200]
rows = []
for f in glob.glob(os.path.join(LOGS, 'qteg_*.out')):   # main simulation logs only (not sens_*.out)
    t = open(f).read()
    m = re.search(r'Block:\s+(\d+)', t)
    if not m:
        continue
    b = int(m.group(1)); done = re.search(r'done in (\d+)s', t)
    rows.append(dict(block=b, node=re.search(r'Node:\s+(\S+)', t).group(1),
                     cpu=re.search(r'CPU:\s+(.*)', t).group(1).strip(),
                     secs=int(done.group(1)) if done else '',
                     scenario=b // len(SAMPLE_SIZES) + 1, n=SAMPLE_SIZES[b % len(SAMPLE_SIZES)]))
rows.sort(key=lambda r: r['block'])
with open(os.path.join(OUT, 'QTEG_JEL_v9_block_cpu.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=['block', 'node', 'cpu', 'secs', 'scenario', 'n']); w.writeheader(); w.writerows(rows)
print(f"{len(rows)} blocks -> {os.path.join(OUT, 'QTEG_JEL_v9_block_cpu.csv')}")
