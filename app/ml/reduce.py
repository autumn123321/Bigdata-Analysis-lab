"""Dimensionality reduction: PCA and TruncatedSVD, with clustering comparison."""
from __future__ import annotations

import time

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import StandardScaler

from .cluster import _cluster_metrics


def _cluster_assign(X, algo, n_clusters):
    if algo == 'agglomerative':
        # fit on subsample then assign all by nearest centroid (same approximation as train)
        max_fit = min(len(X), 2500)
        rng = np.random.default_rng(42)
        idx = rng.choice(len(X), max_fit, replace=False) if len(X) > max_fit else np.arange(len(X))
        lab_fit = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward').fit_predict(X[idx])
        cents = np.vstack([X[idx][lab_fit == c].mean(axis=0) for c in range(n_clusters)])
        d = ((X[:, None, :] - cents[None, :, :]) ** 2).sum(axis=2)
        return d.argmin(axis=1)
    return KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit_predict(X)


def _compare_clustering(X_full, X_low, n_clusters=6, algo='kmeans'):
    lab_full = _cluster_assign(X_full, algo, n_clusters)
    lab_low = _cluster_assign(X_low, algo, n_clusters)
    agree = _label_agreement(lab_full, lab_low)
    return {
        'cluster_algo': algo,
        'k': int(n_clusters),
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


def _make_scaler(algo):
    """PCA 用「减均值 + 除标准差」；TruncatedSVD 刻意不中心化，只除标准差。

    TruncatedSVD 的设计前提就是不做中心化（才能直接吃稀疏矩阵）。这里给它
    with_mean=False，是为了让两个算法在数学前提上真正区分开，而不是把同一份
    已中心化的矩阵喂给两者、比出两个几乎一样的数字。
    """
    return StandardScaler(with_mean=(algo != 'truncated_svd'))


def train_reducers(uids, X, n_components=8, viz_dims=2, cluster_k=6):
    scaler_pca = _make_scaler('pca')
    scaler_svd = _make_scaler('truncated_svd')
    Xs_pca = scaler_pca.fit_transform(X)
    Xs_svd = scaler_svd.fit_transform(X)
    n_comp = min(n_components, Xs_pca.shape[1], Xs_pca.shape[0] - 1)
    results = {}

    # PCA（中心化 + 缩放）
    t0 = time.perf_counter()
    pca = PCA(n_components=n_comp, random_state=42)
    Z = pca.fit_transform(Xs_pca)
    sec = time.perf_counter() - t0
    explained = pca.explained_variance_ratio_
    Z2 = Z[:, :viz_dims]
    compare = _compare_clustering(Xs_pca, Z, n_clusters=cluster_k)
    coords = {int(u): Z2[i].astype(float).tolist() for i, u in enumerate(uids)}
    results['pca'] = {
        'algo': 'pca',
        'display_name': 'PCA',
        'model': pca,
        'scaler': scaler_pca,
        'preprocess': {'centered': True, 'scaled': True,
                       'note': '减均值 + 除标准差（PCA 必须中心化）'},
        'params': {'n_components': n_comp, 'viz_dims': viz_dims},
        'original_dims': int(Xs_pca.shape[1]),
        'reduced_dims': int(n_comp),
        'explained_variance_ratio': [float(x) for x in explained],
        'cumulative_variance': float(explained.sum()),
        'coords_2d': coords,
        'matrix_reduced': Z.astype(np.float32),
        'user_ids': [int(u) for u in uids],
        'cluster_compare': {
            'cluster_algo': compare['cluster_algo'],
            'k': compare['k'],
            'metrics_original': compare['metrics_original'],
            'metrics_reduced': compare['metrics_reduced'],
            'label_agreement': compare['label_agreement'],
        },
        'labels_reduced_kmeans': {int(u): int(l) for u, l in zip(uids, compare['labels_reduced'])},
        'train_seconds': round(sec, 3),
        'memory_note': f'input={Xs_pca.nbytes}B reduced={Z.nbytes}B',
    }

    # TruncatedSVD（不中心化，只除标准差 —— 保留均值偏移，与 PCA 形成真实对照）
    t0 = time.perf_counter()
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    Zs = svd.fit_transform(Xs_svd)
    sec = time.perf_counter() - t0
    explained = svd.explained_variance_ratio_
    Z2 = Zs[:, :viz_dims]
    compare = _compare_clustering(Xs_svd, Zs, n_clusters=cluster_k)
    coords = {int(u): Z2[i].astype(float).tolist() for i, u in enumerate(uids)}
    results['truncated_svd'] = {
        'algo': 'truncated_svd',
        'display_name': 'TruncatedSVD',
        'model': svd,
        'scaler': scaler_svd,
        'preprocess': {'centered': False, 'scaled': True,
                       'note': '仅除标准差，不减均值（TruncatedSVD 保留均值偏移）'},
        'params': {'n_components': n_comp, 'viz_dims': viz_dims},
        'original_dims': int(Xs_svd.shape[1]),
        'reduced_dims': int(n_comp),
        'explained_variance_ratio': [float(x) for x in explained],
        'cumulative_variance': float(explained.sum()),
        'coords_2d': coords,
        'matrix_reduced': Zs.astype(np.float32),
        'user_ids': [int(u) for u in uids],
        'cluster_compare': {
            'cluster_algo': compare['cluster_algo'],
            'k': compare['k'],
            'metrics_original': compare['metrics_original'],
            'metrics_reduced': compare['metrics_reduced'],
            'label_agreement': compare['label_agreement'],
        },
        'labels_reduced_kmeans': {int(u): int(l) for u, l in zip(uids, compare['labels_reduced'])},
        'train_seconds': round(sec, 3),
        'memory_note': f'input={Xs_svd.nbytes}B reduced={Zs.nbytes}B',
    }
    return results


def _pick_k_for_variance(ratios, threshold):
    cum = np.cumsum(np.asarray(ratios, dtype=np.float64))
    k = int(np.searchsorted(cum, float(threshold)) + 1)
    return min(k, len(cum))


def reduce_on_demand(uids, X, algo, n_components=None, variance_threshold=None,
                     cluster_algo='kmeans', n_clusters=6, viz_dims=2):
    """Recompute reduction with user-specified dims / variance threshold / compare clustering.

    Not persisted; registered artifacts remain the 8-dim default versions.
    """
    scaler = _make_scaler(algo)
    Xs = scaler.fit_transform(X)
    max_comp = min(Xs.shape[1], Xs.shape[0] - 1)
    ctor = PCA if algo == 'pca' else TruncatedSVD
    display = 'PCA' if algo == 'pca' else 'TruncatedSVD'
    preprocess = ({'centered': True, 'scaled': True,
                   'note': '减均值 + 除标准差（PCA 必须中心化）'} if algo == 'pca' else
                  {'centered': False, 'scaled': True,
                   'note': '仅除标准差，不减均值（TruncatedSVD 保留均值偏移）'})

    t0 = time.perf_counter()
    if variance_threshold is not None:
        full = ctor(n_components=max_comp, random_state=42).fit(Xs)
        k = _pick_k_for_variance(full.explained_variance_ratio_, variance_threshold)
        k = max(k, viz_dims)
    else:
        k = min(int(n_components or 8), max_comp)
    model = ctor(n_components=k, random_state=42)
    Z = model.fit_transform(Xs)
    sec = time.perf_counter() - t0
    ratios = model.explained_variance_ratio_

    compare = _compare_clustering(Xs, Z, n_clusters=n_clusters, algo=cluster_algo)
    coords = {int(u): Z[i, :viz_dims].astype(float).tolist() for i, u in enumerate(uids)}
    return {
        'algo': algo,
        'display_name': display,
        'scaler': scaler,
        'preprocess': preprocess,
        'params': {
            'n_components': int(k),
            'viz_dims': viz_dims,
            'variance_threshold': float(variance_threshold) if variance_threshold is not None else None,
            'cluster_algo': cluster_algo,
            'n_clusters': int(n_clusters),
            'on_demand': True,
        },
        'original_dims': int(Xs.shape[1]),
        'reduced_dims': int(k),
        'explained_variance_ratio': [float(x) for x in ratios],
        'cumulative_variance': float(ratios.sum()),
        'coords_2d': coords,
        'labels_reduced_kmeans': {int(u): int(l) for u, l in zip(uids, compare['labels_reduced'])},
        'cluster_compare': {
            'cluster_algo': compare['cluster_algo'],
            'k': compare['k'],
            'metrics_original': compare['metrics_original'],
            'metrics_reduced': compare['metrics_reduced'],
            'label_agreement': compare['label_agreement'],
        },
        'train_seconds': round(sec, 3),
        'memory_note': f'input={Xs.nbytes}B reduced={Z.nbytes}B（按需计算，未写入登记产物）',
    }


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
        'preprocess': entry.get('preprocess'),
        'train_seconds': entry['train_seconds'],
        'memory_note': entry['memory_note'],
        'model_version': entry.get('model_version'),
    }
