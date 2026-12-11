"""Train REASON using an existing local NTU120 dataset (no downloads).

    conda run -n reason python run_ntu120.py --data-dir D:/KLTN_Huy/data/ntu120
    conda run -n reason python run_ntu120.py --data-dir D:/KLTN_Huy/data/ntu120 --check-only
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
CFG = {
    'joint': 'config_skeleton_crl.yaml',
    'bone': 'config_skeleton_crl_b.yaml',
    'joint_vel': 'config_skeleton_crl_jm.yaml',
    'bone_vel': 'config_skeleton_crl_bm.yaml',
}
DATA_FILES = {'xset': 'NTU120_CSet.npz', 'xsub': 'NTU120_CSub.npz'}


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('must be at least 1')
    return value


def local_path(value):
    path = Path(value).expanduser()
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def check_dataset(path):
    """Read array headers only; do not load the ~20 GB dataset into RAM."""
    if not path.is_file():
        raise FileNotFoundError(
            f'Local dataset not found: {path}\n'
            'Use --data-dir <folder containing NTU120_*.npz> or --data-path <file.npz>. '
            'Raw skeletons can be prepared separately using data/ntu120/*.py.'
        )
    shapes = {}
    with zipfile.ZipFile(path) as archive:
        for key in ('x_train', 'y_train', 'x_test', 'y_test'):
            with archive.open(key + '.npy') as member:
                version = np.lib.format.read_magic(member)
                readers = {(1, 0): np.lib.format.read_array_header_1_0,
                           (2, 0): np.lib.format.read_array_header_2_0}
                if version not in readers:
                    raise ValueError(f'{key}: unsupported NPY version {version}')
                shape, _, dtype = readers[version](member)
            if dtype.hasobject:
                raise ValueError(f'{key}: object arrays are unsupported')
            shapes[key] = shape
            print(f'[data] {key}: shape={shape}, dtype={dtype}')
    for split in ('train', 'test'):
        x, y = shapes['x_' + split], shapes['y_' + split]
        if len(x) != 3 or x[0] < 1 or x[1] < 1 or x[2] != 150:
            raise ValueError(f'x_{split}: expected (N, T, 150), got {x}')
        if y != (x[0], 120):
            raise ValueError(f'y_{split}: expected ({x[0]}, 120), got {y}')
    return shapes


def build_config(args, data_path):
    with (ROOT / 'config' / args.split / CFG[args.stream]).open(encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    cfg['work_dir'] = str(local_path(args.work_dir or f'work_dir/ntu120/{args.split}/{args.stream}'))
    cfg['batch_size'] = cfg['test_batch_size'] = args.batch_size
    cfg['num_worker'] = getattr(args, 'num_workers', 4)
    cfg['use_amp'] = True
    cfg['amp_dtype'] = 'bfloat16'
    for key in ('train_feeder_args', 'test_feeder_args'):
        cfg[key].update(data_path=str(data_path), use_mmap=True,
                        mmap_dir=str(local_path(args.mmap_dir)))
        cfg[key]['concepts_csv'] = str(local_path(cfg[key]['concepts_csv']))
    if args.epochs is not None:
        cfg['num_epoch'] = args.epochs
    if args.gcn_lr is not None:
        cfg['gcn_lr'] = args.gcn_lr
    if args.save_interval is not None:
        cfg['save_interval'] = args.save_interval
    return cfg


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=DATA_FILES, default='xset')
    parser.add_argument('--stream', choices=CFG, default='joint_vel')
    data = parser.add_mutually_exclusive_group()
    data.add_argument('--data-dir', default=os.environ.get('REASON_DATA_DIR', str(ROOT / 'data' / 'ntu120')),
                      help='local folder containing processed NPZ files; also settable via REASON_DATA_DIR')
    data.add_argument('--data-path', help='explicit local NPZ file for the chosen split')
    parser.add_argument('--mmap-dir', default='data/cache', help='local cache used only for compressed NPZ arrays')
    parser.add_argument('--work-dir', help='output directory (default: work_dir/ntu120/<split>/<stream>)')
    parser.add_argument('--epochs', type=positive_int, default=100, help='total training epochs (default: 100)')
    parser.add_argument('--batch-size', type=positive_int, default=128)
    parser.add_argument('--num-workers', type=int, default=4, help='data-loader workers (Windows spawn supported)')
    parser.add_argument('--gcn-lr', type=float, help='encoder LR; e.g. 1e-3 without a pretrained encoder')
    parser.add_argument('--device', default='0', help='CUDA GPU id')
    parser.add_argument('--resume', action='store_true', help='resume from work_dir/last.pth')
    parser.add_argument('--save-interval', type=int, help='checkpoint interval; 0 saves only last/best')
    parser.add_argument('--check-only', action='store_true', help='validate local data/config without training or writing files')
    args = parser.parse_args(argv)
    if args.num_workers < 0:
        parser.error('--num-workers must be at least 0')
    if args.gcn_lr is not None and not args.gcn_lr > 0:
        parser.error('--gcn-lr must be positive')
    if args.save_interval is not None and args.save_interval < 0:
        parser.error('--save-interval must be at least 0')
    data_path = local_path(args.data_path) if args.data_path else local_path(args.data_dir) / DATA_FILES[args.split]
    try:
        shapes = check_dataset(data_path)
        cfg = build_config(args, data_path)
        if shapes['x_train'][0] < args.batch_size:
            raise ValueError('--batch-size exceeds training samples (drop_last=True)')
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        parser.exit(1, f'[error] {exc}\n')
    print(f'[data] local dataset: {data_path}; skipping all raw checks and preprocessing')
    print(f'[config] split={args.split}, stream={args.stream}, batch={args.batch_size}, memory-map=True')
    checkpoint = cfg['model_args'].get('pretrain_chkpt')
    if not checkpoint or not local_path(checkpoint).is_file():
        print('[model] Hyper-GCN checkpoint unavailable: encoder will train from scratch; consider --gcn-lr 1e-3')
    print(f'[train] output: {cfg["work_dir"]}', flush=True)
    if args.check_only:
        print('[check] OK. No data was downloaded, preprocessed, or copied.')
        return 0

    work_dir = Path(cfg['work_dir'])
    work_dir.mkdir(parents=True, exist_ok=True)
    config_path = work_dir / 'local_config.yaml'
    with config_path.open('w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    cmd = [sys.executable, '-u', str(ROOT / 'main.py'), '--config', str(config_path), '--device', args.device]
    if args.resume:
        cmd.append('--resume')
    log_path = work_dir / 'train_log.txt'
    print('[train]', subprocess.list2cmdline(cmd), '\n[train] log ->', log_path, flush=True)
    with log_path.open('a', encoding='utf-8') as log:
        env = dict(os.environ, PYTHONIOENCODING='utf-8')
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding='utf-8', errors='replace', env=env)
        try:
            for line in proc.stdout:
                sys.stdout.write(line)
                log.write(line)
                log.flush()
            return proc.wait()
        finally:
            proc.stdout.close()
            if proc.poll() is None:
                proc.terminate()
                proc.wait()


if __name__ == '__main__':
    raise SystemExit(main())
