"""One command: check raw NTU120 skeletons -> preprocess (skips finished steps) -> train REASON, logging every epoch.

    .venv/Scripts/python run_ntu120.py --split xset --stream joint_vel --epochs 10
"""
import argparse, glob, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
CFG = {'joint': 'config_skeleton_crl.yaml', 'bone': 'config_skeleton_crl_b.yaml',
       'joint_vel': 'config_skeleton_crl_jm.yaml', 'bone_vel': 'config_skeleton_crl_bm.yaml'}
RAW = {'nturgb+d_skeletons': 56880, 'nturgb+d_skeletons120': 57600}  # S001-S017 / S018-S032 file counts

p = argparse.ArgumentParser()
p.add_argument('--split', choices=['xset', 'xsub'], default='xset')
p.add_argument('--stream', choices=list(CFG), default='joint_vel')
p.add_argument('--epochs', type=int, default=None, help='default: num_epoch from config (200)')
p.add_argument('--batch-size', type=int, default=32, help='32 ~ 5GB VRAM (fits 8GB); paper used 164 on 48GB')
a = p.parse_args()

d120 = os.path.join(ROOT, 'data', 'ntu120')
have_npz = all(os.path.exists(os.path.join(d120, f)) for f in ('NTU120_CSet.npz', 'NTU120_CSub.npz'))
if have_npz:
    print('[data] data/ntu120/NTU120_CSet.npz + NTU120_CSub.npz present -> skipping raw check & preprocessing')

# 1. raw data
for d, expected in ({} if have_npz else RAW).items():
    n = len(glob.glob(os.path.join(ROOT, 'data', 'nturgbd_raw', d, '*.skeleton')))
    print(f'[raw] data/nturgbd_raw/{d}: {n} .skeleton files (expected {expected})')
    if n == 0:
        sys.exit(f'Missing raw skeletons in data/nturgbd_raw/{d} -- unzip the NTU zip there.')
    if n < expected:
        print('      WARNING: fewer files than the official release; preprocessing will stop at the first missing one.')

# 2. preprocessing (CTR-GCN pipeline), each step skipped if its output exists
steps = [('get_raw_skes_data.py', 'raw_data/raw_skes_data.pkl'),
         ('get_raw_denoised_data.py', 'denoised_data/raw_denoised_joints.pkl'),
         ('seq_transformation.py', 'NTU120_CSub.npz')]
for script, out in steps:
    if os.path.exists(os.path.join(d120, out)):
        print(f'[prep] {script}: done already ({out})')
        continue
    print(f'[prep] running {script} ...'); t = time.time()
    subprocess.run([PY, script], cwd=d120, check=True)
    print(f'[prep] {script} finished in {(time.time() - t) / 60:.1f} min')

# 3. train, tee stdout to work_dir/train_log.txt
work_dir = os.path.join('work_dir', 'ntu120', a.split, a.stream)
os.makedirs(os.path.join(ROOT, work_dir), exist_ok=True)
cmd = [PY, '-u', 'main.py', '--config', os.path.join('config', a.split, CFG[a.stream]),
       '--work-dir', work_dir, '--batch-size', str(a.batch_size)]
if a.epochs:
    cmd += ['--num-epoch', str(a.epochs)]
log_path = os.path.join(ROOT, work_dir, 'train_log.txt')
print('[train]', ' '.join(cmd), '\n[train] log ->', log_path)
with open(log_path, 'a', encoding='utf-8') as log:
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding='utf-8', errors='replace')
    for line in proc.stdout:
        sys.stdout.write(line); log.write(line); log.flush()
sys.exit(proc.wait())
