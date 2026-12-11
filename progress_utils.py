"""Persist measured evaluation results and ten-epoch progress reports."""
import json
import os
from pathlib import Path


def save_progress(work_dir, completed_epochs, total_epochs, metrics, spatial_count, temporal_count):
    concept_accuracy = (
        metrics['spatial_accuracy_pct'] * spatial_count
        + metrics['temporal_accuracy_pct'] * temporal_count
    ) / (spatial_count + temporal_count)
    report = dict(metrics, completed_epochs=completed_epochs, total_epochs=total_epochs,
                  progress_pct=100 * completed_epochs / total_epochs,
                  concept_accuracy_pct=concept_accuracy)
    folder = Path(work_dir)
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / 'progress_latest.json']
    if completed_epochs % 10 == 0 or completed_epochs == total_epochs:
        paths.append(folder / f'progress_epoch_{completed_epochs:03d}.json')
    for path in paths:
        temp = path.with_name(path.name + '.tmp')
        with temp.open('w', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    if len(paths) > 1:
        print(f"[PROGRESS] {completed_epochs}/{total_epochs} epochs ({report['progress_pct']:.1f}%) | "
              f"Action Top-1: {metrics['action_top1_pct']:.2f}% | "
              f"Concept accuracy: {concept_accuracy:.2f}% | "
              f"All-concepts exact match: {metrics['concept_exact_match_pct']:.2f}%", flush=True)
    return report
