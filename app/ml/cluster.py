"""User clustering on train-period preference profiles: K-Means and Agglomerative."""
from __future__ import annotations

import time
from collections import Counter, defaultdict

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from .data import GENRES


def _cluster_metrics(X, labels):
    labels = np.asarray(labels)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    out = {
        'n_clusters': int(n_clusters),
        'n_noise': int(np.sum(labels == -1)),
        'n_users': int(len(labels)),
    }
    mask = labels >= 0
    if mask.sum() < 3 or n_clusters < 2:
        out.update({'silhouette': None, 'davies_bouldin': None, 'calinski_harabasz': None})
        return out
    Xs, ys = X[mask], labels[mask]
    # silhouette on subsample for speed
    if len(Xs) > 4000:
        rng = np.random.default_rng(42)
        pick = rng.choice(len(Xs), 4000, replace=False)
        Xs, ys = Xs[pick], ys[pick]
    try:
        out['silhouette'] = float(silhouette_score(Xs, ys))
    except Exception:
        out['silhouette'] = None
    try:
        out['davies_bouldin'] = float(davies_bouldin_score(Xs, ys))
    except Exception:
        out['davies_bouldin'] = None
    try:
        out['calinski_harabasz'] = float(calinski_harabasz_score(Xs, ys))
    except Exception:
        out['calinski_harabasz'] = None
    return out


def _summaries(uids, labels, profiles, n_clusters):
    groups = defaultdict(list)
    for u, lab in zip(uids, labels):
        groups[int(lab)].append(int(u))
    summaries = []
    for lab in sorted(groups.keys()):
        members = groups[lab]
        avgs = [profiles[u]['avg_rating'] for u in members]
        counts = [profiles[u]['rating_count'] for u in members]
        genre_counter = Counter()
        for u in members:
            for g in profiles[u]['top_genres']:
                genre_counter[g['genre']] += 1
        top = [{'genre': g, 'users': c} for g, c in genre_counter.most_common(3)]
        summaries.append({
            'cluster_id': int(lab),
            'size': len(members),
            'mean_avg_rating': round(float(np.mean(avgs)), 4) if avgs else None,
            'mean_rating_count': round(float(np.mean(counts)), 2) if counts else None,
            'top_genres': top,
            'sample_user_ids': members[:8],
            'noise': lab == -1,
        })
    return summaries


def fit_one(uids, X, profiles, algo, n_clusters=6):
    """Fit one clustering algorithm; used for registered training and on-demand k."""
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    t0 = time.perf_counter()
    if algo == 'kmeans':
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = model.fit_predict(Xs)
        params = {'n_clusters': n_clusters, 'random_state': 42, 'n_init': 10}
        display_name = 'K-Means'
    elif algo == 'agglomerative':
        # Agglomerative on subsampled fit then nearest centroid assign for all users
        max_fit = min(len(Xs), 2500)
        rng = np.random.default_rng(42)
        fit_idx = rng.choice(len(Xs), max_fit, replace=False) if len(Xs) > max_fit else np.arange(len(Xs))
        agg = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
        lab_fit = agg.fit_predict(Xs[fit_idx])
        # centroids from fit subset
        cents = np.vstack([Xs[fit_idx][lab_fit == k].mean(axis=0) for k in range(n_clusters)])
        # assign all by nearest centroid
        d = ((Xs[:, None, :] - cents[None, :, :]) ** 2).sum(axis=2)
        labels = d.argmin(axis=1)
        model = {'centroids': cents, 'n_clusters': n_clusters}
        params = {'n_clusters': n_clusters, 'linkage': 'ward', 'fit_subsample': int(max_fit)}
        display_name = '层次聚类(Ward)'
    else:
        raise ValueError(f'未知聚类算法 {algo}')
    sec = time.perf_counter() - t0
    return {
        'algo': algo,
        'display_name': display_name,
        'model': model,
        'scaler': scaler,
        'params': params,
        'labels': {int(u): int(l) for u, l in zip(uids, labels)},
        'summaries': _summaries(uids, labels, profiles, n_clusters),
        'metrics': _cluster_metrics(Xs, labels),
        'train_seconds': round(sec, 3),
        'supports_noise': False,
    }


def train_clusters(uids, X, profiles, n_clusters=6):
    return {name: fit_one(uids, X, profiles, name, n_clusters)
            for name in ('kmeans', 'agglomerative')}


def lookup_user(entry, user_id: int):
    labels = entry['labels']
    # JSON 往返后键可能是字符串
    if user_id in labels:
        cid = labels[user_id]
    elif str(user_id) in labels:
        cid = labels[str(user_id)]
    else:
        return {'state': 'unavailable', 'reason': '用户不在训练期画像中（历史不足或不存在）', 'user_id': user_id}
    cid = int(cid)
    summary = next((s for s in entry['summaries'] if s['cluster_id'] == cid), None)
    return {
        'state': 'ok',
        'algo': entry['algo'],
        'display_name': entry['display_name'],
        'user_id': user_id,
        'cluster_id': cid,
        'noise': bool(summary and summary.get('noise')),
        'group_summary': summary,
        'params': entry['params'],
        'metrics': entry['metrics'],
        'model_version': entry.get('model_version'),
    }
