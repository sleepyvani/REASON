"""Run all eight NTU120 split/stream experiments sequentially on one GPU."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

import psutil

ROOT = Path(__file__).resolve().parent
JOBS = [(split, stream) for split in ('xset', 'xsub')
        for stream in ('joint_vel', 'joint', 'bone', 'bone_vel')]


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--device', default='0')
    parser.add_argument('--wait-pid', type=int, help='wait for an already-running training launcher before starting the queue')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        parser.error('epochs/batch-size must be positive; num-workers must be nonnegative')
    data_dir = Path(args.data_dir).resolve()
    for name in ('NTU120_CSet.npz', 'NTU120_CSub.npz'):
        if not (data_dir / name).is_file():
            parser.error(f'Missing local data: {data_dir / name}')
    output = ROOT / 'work_dir' / 'ntu120'
    output.mkdir(parents=True, exist_ok=True)
    status = {'queue_pid': os.getpid(), 'epochs_per_run': args.epochs,
              'jobs': [{'split': split, 'stream': stream, 'status': 'pending'} for split, stream in JOBS]}

    def update():
        status['updated_at_utc'] = datetime.now(timezone.utc).isoformat()
        path = output / 'all_runs_status.json'
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(status, indent=2), encoding='utf-8')
        os.replace(temporary, path)

    if args.wait_pid:
        status['jobs'][0].update(status='running', launcher_pid=args.wait_pid)
        status.update(status='waiting_for_active_run', active_launcher_pid=args.wait_pid)
        update()
        print(f'[queue] Waiting for active launcher PID {args.wait_pid}; no concurrent training.', flush=True)
        try:
            code = psutil.Process(args.wait_pid).wait()
        except psutil.NoSuchProcess:
            code = 0
        if code not in (0, None):
            status.update(status='failed', error=f'Active training launcher exited with {code}')
            update()
            return 1

    # Import after waiting so the idle queue does not initialize PyTorch/CUDA.
    from checkpoint_utils import load_latest
    for job in status['jobs']:
        split, stream = job['split'], job['stream']
        work_dir = output / split / stream
        try:
            checkpoint, _ = load_latest(work_dir)
            if checkpoint is not None and checkpoint['epoch'] + 1 >= args.epochs:
                job['status'] = 'complete'
                update()
                print(f'[queue] Already complete: {split}/{stream}', flush=True)
                continue
            cmd = [sys.executable, '-B', '-u', str(ROOT / 'run_ntu120.py'),
                   '--data-dir', str(data_dir), '--split', split, '--stream', stream,
                   '--epochs', str(args.epochs), '--batch-size', str(args.batch_size),
                   '--num-workers', str(args.num_workers), '--device', args.device,
                   '--gcn-lr', '1e-3', '--save-interval', '5', '--resume']
            print(f'[queue] Starting {split}/{stream}: {args.epochs} epochs', flush=True)
            with subprocess.Popen(cmd, cwd=ROOT, env=dict(os.environ, PYTHONIOENCODING='utf-8')) as process:
                job.update(status='running', launcher_pid=process.pid)
                status.update(status='running', active_job=f'{split}/{stream}')
                update()
                code = process.wait()
            if code:
                raise RuntimeError(f'{split}/{stream} exited with code {code}; see its train_log.txt')
            # Verify that success really reached the requested epoch count.
            checkpoint, _ = load_latest(work_dir)
            if checkpoint is None or checkpoint['epoch'] + 1 < args.epochs:
                raise RuntimeError(f'{split}/{stream} exited without a completed checkpoint')
            del checkpoint
            job['status'] = 'complete'
            update()
        except Exception as exc:
            job.update(status='failed', error=str(exc))
            status.update(status='failed', error=str(exc))
            update()
            print(f'[queue] STOPPED: {exc}', flush=True)
            return 1
    status.update(status='complete', active_job=None)
    update()
    print('[queue] All eight experiments completed.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
