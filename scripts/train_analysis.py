#!/usr/bin/env python3
"""Train iteration-2 analysis models from a completed clean run."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))

from ml.registry import default_clean_task, train_all  # noqa: E402

if __name__ == '__main__':
    task = sys.argv[1] if len(sys.argv) > 1 else default_clean_task()
    print('clean_task =', task)
    result = train_all(task)
    print('state =', result.get('state'))
    if result.get('state') != 'ready':
        print(result)
        sys.exit(1)
    print('analysis_version =', result.get('analysis_version'))
    print('clean_version =', result.get('clean_version'))
    clf = result['classification']
    for k, v in clf.items():
        m = v['metrics_validation']
        print(f"  clf {k}: val F1={m['f1']:.4f} PR-AUC={m['pr_auc']} thr={v['threshold']:.3f}")
    for k, v in result['clustering'].items():
        print(f"  clu {k}: silhouette={v['metrics'].get('silhouette')} k={v['params']['n_clusters']}")
    for k, v in result['reduction'].items():
        print(f"  red {k}: var={v['cumulative_variance']:.4f} dims={v['original_dims']}->{v['reduced_dims']}")
    print('done')
