"""Leakage-safe event features and train-period user preference profiles."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .data import AGE_ORDER, GENRES


def _age_code(age: int) -> float:
    try:
        return float(AGE_ORDER.index(age))
    except ValueError:
        return float(len(AGE_ORDER) // 2)


def build_event_matrix(bundle, mask, global_avg: float):
    """Build design matrix for events selected by mask. Stats use only prior ratings in full stream order."""
    user_ids = bundle['user_ids']
    movie_ids = bundle['movie_ids']
    ratings = bundle['ratings']
    timestamps = bundle['timestamps']
    users = bundle['users']
    movies = bundle['movies']

    order = np.argsort(timestamps, kind='mergesort')
    u_sum = defaultdict(float)
    u_cnt = defaultdict(int)
    m_sum = defaultdict(float)
    m_cnt = defaultdict(int)

    genders = sorted({u['gender'] for u in users.values()})
    occupations = sorted({u['occupation'] for u in users.values()})
    g_index = {g: i for i, g in enumerate(genders)}
    o_index = {o: i for i, o in enumerate(occupations)}

    n_feat = 1 + len(genders) + len(occupations) + len(GENRES) + 3  # age + onehots + genres + stats
    idx = np.flatnonzero(mask)
    want = set(idx.tolist())
    X = np.zeros((len(idx), n_feat), dtype=np.float32)
    y = np.zeros(len(idx), dtype=np.int8)
    meta_u = np.zeros(len(idx), dtype=np.int32)
    meta_m = np.zeros(len(idx), dtype=np.int32)
    meta_t = np.zeros(len(idx), dtype=np.int64)
    write = {int(i): k for k, i in enumerate(idx)}

    for pos in order:
        u = int(user_ids[pos])
        m = int(movie_ids[pos])
        r = float(ratings[pos])
        t = int(timestamps[pos])
        if pos in want:
            row = write[pos]
            user = users.get(u)
            movie = movies.get(m)
            if user is None or movie is None:
                # leave zeros; label still set
                y[row] = 1 if r >= 4 else 0
                meta_u[row] = u
                meta_m[row] = m
                meta_t[row] = t
            else:
                col = 0
                X[row, col] = _age_code(user['age']); col += 1
                if user['gender'] in g_index:
                    X[row, col + g_index[user['gender']]] = 1.0
                col += len(genders)
                if user['occupation'] in o_index:
                    X[row, col + o_index[user['occupation']]] = 1.0
                col += len(occupations)
                X[row, col:col + len(GENRES)] = movie['genre_vec']
                col += len(GENRES)
                X[row, col] = (u_sum[u] / u_cnt[u]) if u_cnt[u] else global_avg
                X[row, col + 1] = (m_sum[m] / m_cnt[m]) if m_cnt[m] else global_avg
                X[row, col + 2] = float(u_cnt[u])
                y[row] = 1 if r >= 4 else 0
                meta_u[row] = u
                meta_m[row] = m
                meta_t[row] = t
        u_sum[u] += r
        u_cnt[u] += 1
        m_sum[m] += r
        m_cnt[m] += 1

    schema = {
        'genders': genders,
        'occupations': occupations,
        'genres': list(GENRES),
        'n_features': n_feat,
        'feature_blocks': ['age_ordinal', 'gender_onehot', 'occupation_onehot', 'genre_multihot',
                           'user_avg_before', 'movie_avg_before', 'user_cnt_before'],
    }
    # final running stats after full pass over train+later? We only updated while scanning all events in time order.
    # For inference we need train-period end stats separately — built in build_train_stats.
    return X, y, {'user_ids': meta_u, 'movie_ids': meta_m, 'timestamps': meta_t}, schema


def build_train_stats(bundle, train_mask):
    """Aggregate stats using only training-period ratings (for inference fallback / profiles)."""
    user_ids = bundle['user_ids'][train_mask]
    movie_ids = bundle['movie_ids'][train_mask]
    ratings = bundle['ratings'][train_mask]
    timestamps = bundle['timestamps'][train_mask]
    order = np.argsort(timestamps, kind='mergesort')

    u_sum = defaultdict(float)
    u_cnt = defaultdict(int)
    m_sum = defaultdict(float)
    m_cnt = defaultdict(int)
    # genre-weighted preference per user
    users = bundle['users']
    movies = bundle['movies']
    genre_sum = defaultdict(lambda: np.zeros(len(GENRES), dtype=np.float64))
    genre_cnt = defaultdict(lambda: np.zeros(len(GENRES), dtype=np.float64))

    for pos in order:
        u = int(user_ids[pos])
        m = int(movie_ids[pos])
        r = float(ratings[pos])
        u_sum[u] += r
        u_cnt[u] += 1
        m_sum[m] += r
        m_cnt[m] += 1
        movie = movies.get(m)
        if movie is not None:
            g = movie['genre_vec']
            genre_sum[u] += g * r
            genre_cnt[u] += g

    global_avg = float(ratings.mean()) if len(ratings) else 3.5
    user_avg = {u: u_sum[u] / u_cnt[u] for u in u_cnt}
    movie_avg = {m: m_sum[m] / m_cnt[m] for m in m_cnt}
    user_cnt = dict(u_cnt)
    movie_cnt = dict(m_cnt)

    # preference = mean rating on each genre (train only)
    profiles = {}
    for u, user in users.items():
        g_cnt = genre_cnt[u]
        g_sum = genre_sum[u]
        pref = np.zeros(len(GENRES), dtype=np.float32)
        for i in range(len(GENRES)):
            pref[i] = float(g_sum[i] / g_cnt[i]) if g_cnt[i] > 0 else global_avg
        # center by user mean
        pref = pref - float(user_avg.get(u, global_avg))
        vec = np.concatenate([
            pref,
            np.array([
                float(user_avg.get(u, global_avg)),
                float(np.log1p(user_cnt.get(u, 0))),
                _age_code(user['age']),
                1.0 if user['gender'] == 'M' else 0.0,
                1.0 if user['gender'] == 'F' else 0.0,
                float(user['occupation']),
            ], dtype=np.float32),
        ])
        profiles[u] = {
            'vector': vec,
            'rating_count': int(user_cnt.get(u, 0)),
            'avg_rating': float(user_avg.get(u, global_avg)),
            'top_genres': _top_genres(pref, 3),
        }

    dim_names = [f'genre_pref_{g}' for g in GENRES] + [
        'user_avg', 'log_rating_cnt', 'age_code', 'gender_M', 'gender_F', 'occupation'
    ]
    return {
        'global_avg': global_avg,
        'user_avg': user_avg,
        'movie_avg': movie_avg,
        'user_cnt': user_cnt,
        'movie_cnt': movie_cnt,
        'profiles': profiles,
        'dim_names': dim_names,
    }


def _top_genres(pref: np.ndarray, k: int):
    order = np.argsort(-pref)[:k]
    return [{'genre': GENRES[i], 'score': float(pref[i])} for i in order]


def vectorize_event(user, movie, stats, schema, t_user_avg=None, t_movie_avg=None, t_user_cnt=None):
    """Build one feature row for inference using train-period stats (or provided prior stats)."""
    genders = schema['genders']
    occupations = schema['occupations']
    g_index = {g: i for i, g in enumerate(genders)}
    o_index = {o: i for i, o in enumerate(occupations)}
    n_feat = schema['n_features']
    x = np.zeros(n_feat, dtype=np.float32)
    global_avg = stats['global_avg']
    col = 0
    x[col] = _age_code(user['age']); col += 1
    if user['gender'] in g_index:
        x[col + g_index[user['gender']]] = 1.0
    col += len(genders)
    if user['occupation'] in o_index:
        x[col + o_index[user['occupation']]] = 1.0
    col += len(occupations)
    x[col:col + len(GENRES)] = movie['genre_vec']
    col += len(GENRES)
    uid = None  # filled by caller via stats keys
    x[col] = float(t_user_avg if t_user_avg is not None else global_avg)
    x[col + 1] = float(t_movie_avg if t_movie_avg is not None else global_avg)
    x[col + 2] = float(t_user_cnt if t_user_cnt is not None else 0.0)
    return x


def profile_matrix(profiles: dict):
    uids = sorted(profiles.keys())
    if not uids:
        return uids, np.zeros((0, 1), dtype=np.float32)
    X = np.stack([profiles[u]['vector'] for u in uids]).astype(np.float32)
    return uids, X
