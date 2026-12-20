"""Global snapshot builder and single-genre business tools for Assignment 4 (PCA + K-Means)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples, silhouette_score

WORK_DIR = Path(__file__).resolve().parent
LAB_ROOT = WORK_DIR.parent
CLEAN_RUN_DIR = LAB_ROOT / "runtime" / "runs" / "20261021T085812-6eb43b2c"
CLEAN_DIR = CLEAN_RUN_DIR / "clean"
MANIFEST_PATH = CLEAN_RUN_DIR / "manifest.json"

DATA_DIR = WORK_DIR / "data"
SNAPSHOT_NPZ = DATA_DIR / "snapshot.npz"
SNAPSHOT_META = DATA_DIR / "snapshot_meta.json"
GLOBAL_SPLIT_JSON = DATA_DIR / "global_split.json"

GENRES = [
    "Action",
    "Adventure",
    "Animation",
    "Children's",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]
TARGET_10_GENRES = [
    "Action",
    "Adventure",
    "Animation",
    "Comedy",
    "Crime",
    "Drama",
    "Horror",
    "Romance",
    "Sci-Fi",
    "Thriller",
]
GENRE_TO_IDX = {g: i for i, g in enumerate(GENRES)}

PCA_CANDIDATES = [2, 4, 6, 8, 10, 12]
KMEANS_CANDIDATES = [2, 3, 4, 5, 6]
SEED = 42


def _parse_dat(path: Path, n_fields: int) -> list[list[str]]:
    rows: list[list[str]] = []
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("::")
            if len(parts) == n_fields:
                rows.append(parts)
    return rows


def ensure_snapshot(force: bool = False) -> dict[str, Any]:
    """Build and freeze the global T1 18-D user profile snapshot and 64/16/20 split."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not force and SNAPSHOT_NPZ.exists() and SNAPSHOT_META.exists() and GLOBAL_SPLIT_JSON.exists():
        return json.loads(SNAPSHOT_META.read_text(encoding="utf-8"))

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    t1 = int(manifest["T1"])
    clean_version = str(manifest["clean_version"])

    movies_raw = _parse_dat(CLEAN_DIR / "movies.dat", 3)
    movie_genres: dict[int, np.ndarray] = {}
    for mid_s, _title, genres_s in movies_raw:
        vec = np.zeros(len(GENRES), dtype=np.int32)
        for g in genres_s.split("|"):
            idx = GENRE_TO_IDX.get(g)
            if idx is not None:
                vec[idx] = 1
        movie_genres[int(mid_s)] = vec

    ratings_raw = _parse_dat(CLEAN_DIR / "ratings.dat", 4)
    total_counts: dict[int, int] = {}
    high_counts: dict[int, int] = {}
    user_genre_counts: dict[int, np.ndarray] = {}

    for uid_s, mid_s, r_s, ts_s in ratings_raw:
        ts = int(ts_s)
        if ts > t1:
            continue
        uid = int(uid_s)
        mid = int(mid_s)
        r = float(r_s)
        total_counts[uid] = total_counts.get(uid, 0) + 1
        if r >= 4.0:
            high_counts[uid] = high_counts.get(uid, 0) + 1
            if uid not in user_genre_counts:
                user_genre_counts[uid] = np.zeros(len(GENRES), dtype=np.int32)
            gvec = movie_genres.get(mid)
            if gvec is not None:
                user_genre_counts[uid] += gvec

    eligible_uids = sorted(
        uid
        for uid, cnt in total_counts.items()
        if cnt >= 20 and high_counts.get(uid, 0) >= 1 and user_genre_counts[uid].sum() > 0
    )

    n = len(eligible_uids)
    user_ids = np.array(eligible_uids, dtype=np.int32)
    counts_mat = np.vstack([user_genre_counts[u] for u in eligible_uids]).astype(np.int32)
    row_sums = counts_mat.sum(axis=1, keepdims=True).astype(np.float64)
    profiles = counts_mat.astype(np.float64) / row_sums

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n)
    n_fit = int(math.floor(0.64 * n))
    n_val_end = int(math.floor(0.80 * n))

    fit_idx = np.sort(perm[:n_fit]).astype(np.int32)
    val_idx = np.sort(perm[n_fit:n_val_end]).astype(np.int32)
    test_idx = np.sort(perm[n_val_end:]).astype(np.int32)

    np.savez_compressed(
        SNAPSHOT_NPZ,
        user_ids=user_ids,
        X=profiles,
        high_genre_counts=counts_mat,
        fit_idx=fit_idx,
        val_idx=val_idx,
        test_idx=test_idx,
    )

    split_payload = {
        "seed": SEED,
        "T1": t1,
        "clean_version": clean_version,
        "n_total_eligible": n,
        "fit_user_ids": user_ids[fit_idx].tolist(),
        "val_user_ids": user_ids[val_idx].tolist(),
        "test_user_ids": user_ids[test_idx].tolist(),
    }
    GLOBAL_SPLIT_JSON.write_text(json.dumps(split_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    meta = {
        "clean_task_id": manifest["task_id"],
        "clean_version": clean_version,
        "T1": t1,
        "seed": SEED,
        "genres": GENRES,
        "n_eligible_users": n,
        "n_fit_global": int(len(fit_idx)),
        "n_val_global": int(len(val_idx)),
        "n_test_global": int(len(test_idx)),
    }
    SNAPSHOT_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def _load_snapshot() -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    meta = ensure_snapshot()
    data = np.load(SNAPSHOT_NPZ)
    return meta, {k: data[k] for k in data.files}


def equidistant_sample_indices(n: int, max_m: int = 32) -> list[int]:
    """Select m = min(32, n) equidistant indices from a sorted sequence of length n."""
    if n <= 0:
        return []
    m = min(max_m, n)
    if m == 1:
        return [0]
    return [int(math.floor(i * (n - 1) / (m - 1))) for i in range(m)]


def _filter_genre_splits(snap: dict[str, np.ndarray], genre: str):
    if genre not in GENRE_TO_IDX:
        raise ValueError(f"未知电影类型: {genre}，仅支持 {GENRES}")
    g_idx = GENRE_TO_IDX[genre]
    user_ids = snap["user_ids"]
    X = snap["X"]
    counts = snap["high_genre_counts"][:, g_idx]

    def _subset(indices: np.ndarray):
        mask = counts[indices] >= 5
        chosen = indices[mask]
        # Indices in fit_idx/val_idx/test_idx are already sorted ascending by user_id
        order = np.argsort(user_ids[chosen], kind="mergesort")
        chosen = chosen[order]
        return user_ids[chosen], X[chosen]

    fit_ids, X_fit = _subset(snap["fit_idx"])
    val_ids, X_val = _subset(snap["val_idx"])
    test_ids, X_test = _subset(snap["test_idx"])
    return fit_ids, X_fit, val_ids, X_val, test_ids, X_test


def _top10_neighbors(query_mat: np.ndarray, ref_mat: np.ndarray, ref_ids: np.ndarray) -> np.ndarray:
    """Return (n_query, 10) fit user IDs ordered by Euclidean dist asc, user_id asc."""
    dists = cdist(query_mat, ref_mat, metric="euclidean")
    out = np.empty((query_mat.shape[0], 10), dtype=np.int32)
    for i in range(query_mat.shape[0]):
        order = np.lexsort((ref_ids, dists[i]))[:10]
        out[i] = ref_ids[order]
    return out


def _neighbor_kept_counts(orig_top10: np.ndarray, red_top10: np.ndarray) -> np.ndarray:
    kept = np.empty(orig_top10.shape[0], dtype=np.int32)
    for i in range(orig_top10.shape[0]):
        kept[i] = len(set(orig_top10[i].tolist()) & set(red_top10[i].tolist()))
    return kept


def evaluate_dim_reduction(genre: str, output_dir: Path) -> dict[str, Any]:
    """Single-genre PCA dimension reduction & Top-10 neighbor retention evaluation."""
    output_dir.mkdir(parents=True, exist_ok=True)
    meta, snap = _load_snapshot()
    fit_ids, X_fit, val_ids, X_val, test_ids, X_test = _filter_genre_splits(snap, genre)

    n_fit, n_val, n_test = int(len(fit_ids)), int(len(val_ids)), int(len(test_ids))
    if n_fit < 12 or n_val < 1 or n_test < 1:
        result = {
            "task_type": "dim_reduction",
            "genre": genre,
            "status": "unavailable",
            "reason": f"样本不足：fit={n_fit} (需>=12), val={n_val} (需>=1), test={n_test} (需>=1)",
            "clean_version": meta["clean_version"],
            "T1": meta["T1"],
            "seed": SEED,
            "counts": {"fit": n_fit, "val": n_val, "test": n_test},
        }
        (output_dir / f"dim_reduction_{genre}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return result

    val_orig_top10 = _top10_neighbors(X_val, X_fit, fit_ids)
    candidates: list[dict[str, Any]] = []
    fitted_models: dict[int, PCA] = {}

    for d in PCA_CANDIDATES:
        pca = PCA(n_components=d, svd_solver="full", random_state=SEED)
        Z_fit = pca.fit_transform(X_fit)
        Z_val = pca.transform(X_val)
        X_val_recon = pca.inverse_transform(Z_val)
        cum_var = float(np.sum(pca.explained_variance_ratio_))
        val_rmse = float(np.sqrt(np.mean((X_val - X_val_recon) ** 2)))
        val_red_top10 = _top10_neighbors(Z_val, Z_fit, fit_ids)
        val_kept = _neighbor_kept_counts(val_orig_top10, val_red_top10)
        val_ret = float(np.mean(val_kept / 10.0))
        candidates.append({
            "d": d,
            "cum_explained_variance": round(cum_var, 6),
            "val_retention": round(val_ret, 6),
            "val_rmse": round(val_rmse, 6),
            "meets_80_threshold": bool(cum_var >= 0.80 and val_ret >= 0.80),
        })
        fitted_models[d] = pca

    qualified = [c["d"] for c in candidates if c["meets_80_threshold"]]
    selected_d = min(qualified) if qualified else 18
    compression_ratio = round(1.0 - selected_d / 18.0, 6)

    test_orig_top10 = _top10_neighbors(X_test, X_fit, fit_ids)
    if selected_d == 18:
        test_red_top10 = test_orig_top10.copy()
        test_rmse = 0.0
    else:
        pca_sel = fitted_models[selected_d]
        Z_fit_sel = pca_sel.transform(X_fit)
        Z_test_sel = pca_sel.transform(X_test)
        X_test_recon = pca_sel.inverse_transform(Z_test_sel)
        test_rmse = float(np.sqrt(np.mean((X_test - X_test_recon) ** 2)))
        test_red_top10 = _top10_neighbors(Z_test_sel, Z_fit_sel, fit_ids)

    test_kept_all = _neighbor_kept_counts(test_orig_top10, test_red_top10)
    test_retention = float(np.mean(test_kept_all / 10.0))
    acceptance_status = "通过" if test_retention >= 0.80 else "需复核"

    sample_idx = equidistant_sample_indices(n_test, max_m=32)
    sampled_details: list[dict[str, Any]] = []
    for idx in sample_idx:
        kept_cnt = int(test_kept_all[idx])
        sampled_details.append({
            "user_id": int(test_ids[idx]),
            "kept_count": kept_cnt,
            "fallback_candidate": bool(kept_cnt < 8),
            "orig_top10": [int(x) for x in test_orig_top10[idx]],
            "reduced_top10": [int(x) for x in test_red_top10[idx]],
        })

    fallback_count = sum(1 for item in sampled_details if item["fallback_candidate"])
    worst_item = min(sampled_details, key=lambda item: (item["kept_count"], item["user_id"]))

    result = {
        "task_type": "dim_reduction",
        "genre": genre,
        "status": "completed",
        "reason": "",
        "clean_version": meta["clean_version"],
        "T1": meta["T1"],
        "seed": SEED,
        "counts": {"fit": n_fit, "val": n_val, "test": n_test},
        "candidates": candidates,
        "selected_d": selected_d,
        "compression_ratio": compression_ratio,
        "test_metrics": {
            "test_retention": round(test_retention, 6),
            "test_rmse": round(test_rmse, 6),
            "acceptance_status": acceptance_status,
        },
        "spot_check": {
            "sampled_count": len(sampled_details),
            "fallback_count": fallback_count,
            "worst_user": {
                "user_id": worst_item["user_id"],
                "kept_count": worst_item["kept_count"],
            },
            "sampled_users": sampled_details,
        },
    }
    (output_dir / f"dim_reduction_{genre}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def evaluate_clustering(genre: str, output_dir: Path) -> dict[str, Any]:
    """Single-genre K-Means clustering, validation selection, and 32-user boundary audit."""
    output_dir.mkdir(parents=True, exist_ok=True)
    meta, snap = _load_snapshot()
    fit_ids, X_fit, val_ids, X_val, test_ids, X_test = _filter_genre_splits(snap, genre)

    n_fit, n_val, n_test = int(len(fit_ids)), int(len(val_ids)), int(len(test_ids))
    if n_fit < 6 or n_val < 2 or n_test < 2:
        result = {
            "task_type": "clustering",
            "genre": genre,
            "status": "unavailable",
            "reason": f"样本不足：fit={n_fit} (需>=6), val={n_val} (需>=2), test={n_test} (需>=2)",
            "clean_version": meta["clean_version"],
            "T1": meta["T1"],
            "seed": SEED,
            "counts": {"fit": n_fit, "val": n_val, "test": n_test},
        }
        (output_dir / f"clustering_{genre}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return result

    candidates: list[dict[str, Any]] = []
    models: dict[int, KMeans] = {}
    for k in KMEANS_CANDIDATES:
        km = KMeans(
            n_clusters=k,
            init="k-means++",
            random_state=SEED,
            n_init=20,
            max_iter=300,
            tol=1e-4,
            algorithm="lloyd",
        )
        km.fit(X_fit)
        val_labels = km.predict(X_val)
        n_unique = len(np.unique(val_labels))
        val_sil = float(silhouette_score(X_val, val_labels, metric="euclidean")) if n_unique >= 2 else None
        candidates.append({
            "k": k,
            "val_unique_clusters": int(n_unique),
            "val_silhouette": round(val_sil, 6) if val_sil is not None else None,
            "_raw_val_sil": val_sil,
        })
        models[k] = km

    valid_cands = [c for c in candidates if c["_raw_val_sil"] is not None]
    if not valid_cands:
        result = {
            "task_type": "clustering",
            "genre": genre,
            "status": "unavailable",
            "reason": "所有候选 K 在验证集上均退化为单簇，无法计算轮廓系数",
            "clean_version": meta["clean_version"],
            "T1": meta["T1"],
            "seed": SEED,
            "counts": {"fit": n_fit, "val": n_val, "test": n_test},
        }
        (output_dir / f"clustering_{genre}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return result

    max_sil = max(c["_raw_val_sil"] for c in valid_cands)
    near_best = [c for c in valid_cands if max_sil - c["_raw_val_sil"] <= 1e-12]
    chosen_cand = min(near_best, key=lambda c: c["k"])
    selected_k = int(chosen_cand["k"])
    val_sil_selected = float(chosen_cand["_raw_val_sil"])

    for c in candidates:
        c.pop("_raw_val_sil", None)

    km_sel = models[selected_k]
    test_labels = km_sel.predict(X_test)
    if len(np.unique(test_labels)) < 2:
        result = {
            "task_type": "clustering",
            "genre": genre,
            "status": "unavailable",
            "reason": f"选定 K={selected_k} 在测试集上退化为单簇，无法计算测试集轮廓系数",
            "clean_version": meta["clean_version"],
            "T1": meta["T1"],
            "seed": SEED,
            "counts": {"fit": n_fit, "val": n_val, "test": n_test},
        }
        (output_dir / f"clustering_{genre}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return result

    test_sil = float(silhouette_score(X_test, test_labels, metric="euclidean"))
    sq_dists = np.sum((X_test - km_sel.cluster_centers_[test_labels]) ** 2, axis=1)
    dists = np.sqrt(sq_dists)
    mean_sq_dist = float(np.mean(sq_dists))

    cluster_profiles: list[dict[str, Any]] = []
    for c_id in range(selected_k):
        c_count = int(np.sum(test_labels == c_id))
        centroid = km_sel.cluster_centers_[c_id]
        top3 = sorted(
            [(GENRES[j], float(centroid[j])) for j in range(len(GENRES))],
            key=lambda x: (-x[1], x[0]),
        )[:3]
        cluster_profiles.append({
            "cluster": c_id,
            "test_count": c_count,
            "test_ratio": round(c_count / n_test, 6),
            "top3_genres": [{"genre": g, "weight": round(w, 6)} for g, w in top3],
        })

    sample_sils = silhouette_samples(X_test, test_labels, metric="euclidean")
    sample_idx = equidistant_sample_indices(n_test, max_m=32)
    sampled_details: list[dict[str, Any]] = []
    for idx in sample_idx:
        sil_val = float(sample_sils[idx])
        sampled_details.append({
            "user_id": int(test_ids[idx]),
            "cluster": int(test_labels[idx]),
            "centroid_distance": round(float(dists[idx]), 6),
            "silhouette": round(sil_val, 6),
            "_raw_sil": sil_val,
            "needs_review": bool(sil_val < 0.0),
        })

    review_count = sum(1 for item in sampled_details if item["needs_review"])
    worst_item = min(sampled_details, key=lambda item: (item["_raw_sil"], item["user_id"]))
    worst_user = {
        "user_id": worst_item["user_id"],
        "silhouette": worst_item["silhouette"],
    }
    for item in sampled_details:
        item.pop("_raw_sil", None)

    result = {
        "task_type": "clustering",
        "genre": genre,
        "status": "completed",
        "reason": "",
        "clean_version": meta["clean_version"],
        "T1": meta["T1"],
        "seed": SEED,
        "params": {
            "init": "k-means++",
            "random_state": SEED,
            "n_init": 20,
            "max_iter": 300,
            "tol": 1e-4,
            "algorithm": "lloyd",
        },
        "counts": {"fit": n_fit, "val": n_val, "test": n_test},
        "candidates": candidates,
        "selected_k": selected_k,
        "val_silhouette": round(val_sil_selected, 6),
        "test_metrics": {
            "test_silhouette": round(test_sil, 6),
            "mean_sq_centroid_dist": round(mean_sq_dist, 6),
        },
        "cluster_profiles": cluster_profiles,
        "spot_check": {
            "sampled_count": len(sampled_details),
            "review_count": review_count,
            "worst_user": worst_user,
            "sampled_users": sampled_details,
        },
    }

    (output_dir / f"clustering_{genre}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    joblib.dump(km_sel, output_dir / f"clustering_{genre}_model.joblib")
    assignments = [
        {"user_id": int(test_ids[i]), "cluster": int(test_labels[i]), "silhouette": round(float(sample_sils[i]), 6)}
        for i in range(n_test)
    ]
    (output_dir / f"clustering_{genre}_assignments.json").write_text(
        json.dumps(assignments, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result
