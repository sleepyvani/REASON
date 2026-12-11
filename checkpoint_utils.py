"""Full training checkpoints with atomic writes and recovery from a backup."""
import os
from pathlib import Path
import random

import numpy as np
import torch


def capture_rng_state():
    return {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(state):
    if not state:
        return  # Backward compatibility with existing last.pth files.
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state.get('cuda') and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


def atomic_save(state, path, backup=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    try:
        with temporary.open('wb') as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        if backup and path.exists():
            os.replace(path, path.with_name('last_previous.pth'))
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_latest(work_dir):
    """Load on CPU and fall back if the newest checkpoint is incomplete/corrupt."""
    folder = Path(work_dir)
    periodic = sorted(folder.glob('checkpoint_epoch_*.pth'),
                      key=lambda p: int(p.stem.rsplit('_', 1)[1]), reverse=True)
    candidates = [folder / 'last.pth', folder / 'last_previous.pth', *periodic,
                  folder / 'best_model.pth']
    errors = []
    required = {'epoch', 'model_state', 'optimizer_state', 'scheduler_state', 'scaler_state'}
    for path in candidates:
        if not path.is_file():
            continue
        try:
            state = torch.load(path, map_location='cpu', weights_only=False)
            if not isinstance(state, dict) or not required.issubset(state):
                raise ValueError('not a full training checkpoint')
            return state, path
        except Exception as exc:
            errors.append(f'{path.name}: {exc}')
            print(f'[checkpoint] Cannot load {path.name}; trying backup ({exc})')
    if errors:
        raise RuntimeError('No usable training checkpoint. ' + '; '.join(errors))
    return None, None
