"""Dimensionality reduction: PCA and TruncatedSVD, with clustering comparison."""
from __future__ import annotations

import time

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .cluster import _cluster_metrics


def _compare_clustering(X_full, X_low, n_clusters=6):
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    lab_full = km.fit_predict(X_full)
    lab_low = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit_predict(X_low)
    # agreement rate (adjusted by remapping via Hungarian would be better; use simple contingency majority map)
    agree = _label_agreement(lab_full, lab_low)
    return {
        'kmeans_k': n_clusters,
        'metrics_original': _cluster_metrics(X_full, lab_full),
        'metrics_reduced': _cluster_metrics(X_low, lab_low),
        'label_agreement': agree,
        'labels_original': lab_full.astype(int).tolist(),
        'labels_reduced': lab_low.astype(int).tolist(),
    }


def _label_agreement(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    mapping = {}
    for lab in np.unique(a):
        mask = a == lab
        # majority label in b
        vals, cnts = np.unique(b[mask], return_counts=True)
        mapping[int(lab)] = int(vals[cnts.argmax()])
    mapped = np.array([mapping[int(x)] for x in a])
    return float(np.mean(mapped == b))


def train_reducers(uids, X, n_components=8, viz_dims=2, cluster_k=6):
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    n_comp = min(n_components, Xs.shape[1], Xs.shape[0] - 1)
    results = {}

    # PCA
    t0 = time.perf_counter()
    pca = PCA(n_components=n_comp, random_state=42)
    Z = pca.fit_transform(Xs)
    sec = time.perf_counter() - t0
    explained = pca.explained_variance_ratio_
    Z2 = Z[:, :viz_dims]
    compare = _compare_clustering(Xs, Z, n_clusters=cluster_k)
    coords = {int(u): Z2[i].astype(float).tolist() for i, u in enumerate(uids)}
    results['pca'] = {
        'algo': 'pca',
        'display_name': 'PCA',
        'model': pca,
        'scaler': scaler,
        'params': {'n_components': n_comp, 'viz_dims': viz_dims},
        'original_dims': int(Xs.shape[1]),
        'reduced_dims': int(n_comp),
        'explained_variance_ratio': [float(x) for x in explained],
        'cumulative_variance': float(explained.sum()),
        'coords_2d': coords,
        'matrix_reduced': Z.astype(np.float32),
        'user_ids': [int(u) for u in uids],
        'cluster_compare': {
            'kmeans_k': compare['kmeans_k'],
            'metrics_original': compare['metrics_original'],
            'metrics_reduced': compare['metrics_reduced'],
            'label_agreement': compare['label_agreement'],
        },
        'labels_reduced_kmeans': {int(u): int(l) for u, l in zip(uids, compare['labels_reduced'])},
        'train_seconds': round(sec, 3),
        'memory_note': f'input={Xs.nbytes}B reduced={Z.nbytes}B',
    }

    # TruncatedSVD (works on scaled features; mean already removed by StandardScaler)
    t0 = time.perf_counter()
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    Zs = svd.fit_transform(Xs)
    sec = time.perf_counter() - t0
    explained = svd.explained_variance_ratio_
    Z2 = Zs[:, :viz_dims]
    compare = _compare_clustering(Xs, Zs, n_clusters=cluster_k)
    coords = {int(u): Z2[i].astype(float).tolist() for i, u in enumerate(uids)}
    results['truncated_svd'] = {
        'algo': 'truncated_svd',
        'display_name': 'TruncatedSVD',
        'model': svd,
        'scaler': scaler,
        'params': {'n_components': n_comp, 'viz_dims': viz_dims},
        'original_dims': int(Xs.shape[1]),
        'reduced_dims': int(n_comp),
        'explained_variance_ratio': [float(x) for x in explained],
        'cumulative_variance': float(explained.sum()),
        'coords_2d': coords,
        'matrix_reduced': Zs.astype(np.float32),
        'user_ids': [int(u) for u in uids],
        'cluster_compare': {
            'kmeans_k': compare['kmeans_k'],
            'metrics_original': compare['metrics_original'],
            'metrics_reduced': compare['metrics_reduced'],
            'label_agreement': compare['label_agreement'],
        },
        'labels_reduced_kmeans': {int(u): int(l) for u, l in zip(uids, compare['labels_reduced'])},
        'train_seconds': round(sec, 3),
        'memory_note': f'input={Xs.nbytes}B reduced={Zs.nbytes}B',
    }
    return results


def _get_map(d, uid):
    if uid in d:
        return d[uid]
    if str(uid) in d:
        return d[str(uid)]
    return None


def lookup_users(entry, user_ids):
    coords = entry['coords_2d']
    labels = entry.get('labels_reduced_kmeans') or {}
    rows = []
    missing = []
    for uid in user_ids:
        uid = int(uid)
        xy = _get_map(coords, uid)
        if xy is None:
            missing.append(uid)
            continue
        lab = _get_map(labels, uid)
        rows.append({
            'user_id': uid,
            'xy': xy,
            'cluster_id_on_reduced': int(lab) if lab is not None else None,
        })
    return {
        'state': 'ok' if rows else 'unavailable',
        'algo': entry['algo'],
        'display_name': entry['display_name'],
        'points': rows,
        'missing_user_ids': missing,
        'original_dims': entry['original_dims'],
        'reduced_dims': entry['reduced_dims'],
        'cumulative_variance': entry['cumulative_variance'],
        'explained_variance_ratio': entry['explained_variance_ratio'],
        'cluster_compare': entry['cluster_compare'],
        'params': entry['params'],
        'train_seconds': entry['train_seconds'],
        'memory_note': entry['memory_note'],
        'model_version': entry.get('model_version'),
    }
