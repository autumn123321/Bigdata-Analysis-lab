"""Load cleaned MovieLens tables and time splits from an iteration-1 run."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

GENRES = [
    'Action', 'Adventure', 'Animation', "Children's", 'Comedy', 'Crime',
    'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror', 'Musical',
    'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western',
]
AGE_ORDER = [1, 18, 25, 35, 45, 50, 56]


def _parse_dat(path: Path, n_fields: int):
    rows = []
    with path.open(encoding='utf-8', errors='replace') as f:
        for line in f:
            line = line.rstrip('\n')
            if not line:
                continue
            parts = line.split('::')
            if len(parts) != n_fields:
                continue
            rows.append(parts)
    return rows


def load_clean(clean_dir: Path):
    users_raw = _parse_dat(clean_dir / 'users.dat', 5)
    movies_raw = _parse_dat(clean_dir / 'movies.dat', 3)
    ratings_raw = _parse_dat(clean_dir / 'ratings.dat', 4)

    users = {}
    for uid, gender, age, occ, zipc in users_raw:
        users[int(uid)] = {
            'gender': gender,
            'age': int(age),
            'occupation': int(occ),
            'zip': zipc,
        }

    movies = {}
    genre_index = {g: i for i, g in enumerate(GENRES)}
    for mid, title, genres in movies_raw:
        mid = int(mid)
        vec = np.zeros(len(GENRES), dtype=np.float32)
        for g in genres.split('|'):
            if g in genre_index:
                vec[genre_index[g]] = 1.0
        movies[mid] = {'title': title, 'genres': genres, 'genre_vec': vec}

    n = len(ratings_raw)
    user_ids = np.empty(n, dtype=np.int32)
    movie_ids = np.empty(n, dtype=np.int32)
    ratings = np.empty(n, dtype=np.float32)
    timestamps = np.empty(n, dtype=np.int64)
    for i, (u, m, r, t) in enumerate(ratings_raw):
        user_ids[i] = int(u)
        movie_ids[i] = int(m)
        ratings[i] = float(r)
        timestamps[i] = int(t)

    return {
        'users': users,
        'movies': movies,
        'user_ids': user_ids,
        'movie_ids': movie_ids,
        'ratings': ratings,
        'timestamps': timestamps,
    }


def load_manifest(run_dir: Path):
    return json.loads((run_dir / 'manifest.json').read_text(encoding='utf-8'))


def split_mask(timestamps: np.ndarray, t1: int, t2: int):
    train = timestamps <= t1
    valid = (timestamps > t1) & (timestamps <= t2)
    test = timestamps > t2
    return train, valid, test
