"""Versioned analysis artifacts under runtime/analysis/."""
from __future__ import annotations

import datetime
import hashlib
import json
import threading
from pathlib import Path

import joblib
import numpy as np

from . import classify as classify_mod
from . import cluster as cluster_mod
from . import reduce as reduce_mod
from .data import load_clean, load_manifest, split_mask
from .features import build_event_matrix, build_train_stats, profile_matrix, vectorize_event

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'runtime' / 'runs'
ANALYSIS = ROOT / 'runtime' / 'analysis'
ANALYSIS.mkdir(parents=True, exist_ok=True)
LOCK = threading.Lock()
_CACHE = {'bundle': None, 'path': None, 'models': None, 'profiles': None}


def clear_cache():
    _CACHE['bundle'] = None
    _CACHE['path'] = None
    _CACHE['models'] = None
    _CACHE['profiles'] = None


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def dump(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def default_clean_task():
    """Pick newest completed clean run that has clean/ and manifest."""
    best = None
    for status_path in sorted(RUNS.glob('*/status.json'), reverse=True):
        try:
            st = json.loads(status_path.read_text(encoding='utf-8'))
        except Exception:
            continue
        if st.get('state') != 'completed':
            continue
        folder = status_path.parent
        if not (folder / 'clean' / 'ratings.dat').is_file():
            continue
        if not (folder / 'manifest.json').is_file():
            continue
        best = folder.name
        break
    return best


def analysis_dir():
    return ANALYSIS / 'current'


def analysis_status():
    d = analysis_dir()
    report = d / 'report.json'
    if not report.exists():
        return {'state': 'not_ready', 'reason': '分析结果尚未生成，请先训练（train_analysis）'}
    meta = json.loads(report.read_text(encoding='utf-8'))
    return {'state': 'ready', **{k: meta.get(k) for k in (
        'analysis_version', 'clean_version', 'clean_task_id', 'T1', 'T2', 'created_at', 'algorithms')}}


def _load_bundle(task_id: str):
    folder = RUNS / task_id
    key = str(folder / 'clean')
    if _CACHE['path'] == key and _CACHE['bundle'] is not None:
        return _CACHE['bundle'], load_manifest(folder)
    bundle = load_clean(folder / 'clean')
    manifest = load_manifest(folder)
    _CACHE['path'] = key
    _CACHE['bundle'] = bundle
    return bundle, manifest


CLEAN_FILES = ('users.dat', 'movies.dat', 'ratings.dat')


def _clean_problem(task_id: str, verify_hash: bool = True):
    """Return an explicit reason when the clean snapshot is missing or inconsistent."""
    folder = RUNS / task_id
    status_path = folder / 'status.json'
    if not status_path.exists():
        return f'清洗任务不存在：{task_id}'
    try:
        state = json.loads(status_path.read_text(encoding='utf-8')).get('state')
    except Exception as error:
        return f'清洗任务状态无法读取：{error}'
    if state != 'completed':
        return f'清洗任务未完成（当前状态：{state}）'
    if not (folder / 'manifest.json').exists():
        return '清洗任务缺少版本登记 manifest.json'
    clean_dir = folder / 'clean'
    missing = [name for name in CLEAN_FILES if not (clean_dir / name).is_file()]
    if missing:
        return '清洗数据缺失：' + '、'.join(missing)
    if not verify_hash:
        return None
    try:
        manifest = load_manifest(folder)
        actual = {name: hashlib.sha256((clean_dir / name).read_bytes()).hexdigest()
                  for name in CLEAN_FILES}
    except Exception as error:
        return f'清洗数据无法校验：{error}'
    expected = manifest.get('clean_sha256') or {}
    for name in CLEAN_FILES:
        if expected.get(name) and expected[name] != actual[name]:
            return f'清洗数据版本不一致：{name} 的摘要与登记不符'
    version = 'clean-' + hashlib.sha256(
        json.dumps(actual, sort_keys=True).encode()).hexdigest()[:16]
    if manifest.get('clean_version') and manifest['clean_version'] != version:
        return '清洗数据版本与登记版本不一致'
    return None


def train_all(clean_task_id: str | None = None, n_clusters: int = 6, n_components: int = 8):
    with LOCK:
        task_id = clean_task_id or default_clean_task()
        if not task_id:
            return {'state': 'unavailable', 'reason': '没有可用的迭代一清洗完成任务'}
        problem = _clean_problem(task_id)
        if problem:
            return {'state': 'unavailable', 'reason': problem, 'clean_task_id': task_id}
        try:
            bundle, manifest = _load_bundle(task_id)
        except Exception as error:
            return {'state': 'unavailable',
                    'reason': f'清洗数据不可用：{error}', 'clean_task_id': task_id}
        t1, t2 = int(manifest['T1']), int(manifest['T2'])
        train_m, valid_m, test_m = split_mask(bundle['timestamps'], t1, t2)
        if not train_m.any() or not valid_m.any() or not test_m.any():
            return {'state': 'unavailable', 'reason': '时间切分后训练/验证/测试为空'}

        global_avg = float(bundle['ratings'][train_m].mean())
        X_tr, y_tr, _, schema = build_event_matrix(bundle, train_m, global_avg)
        X_va, y_va, _, _ = build_event_matrix(bundle, valid_m, global_avg)
        X_te, y_te, _, _ = build_event_matrix(bundle, test_m, global_avg)

        # optional subsample train for speed while keeping metrics honest on full valid/test
        max_train = 200_000
        if len(X_tr) > max_train:
            rng = np.random.default_rng(42)
            pick = rng.choice(len(X_tr), max_train, replace=False)
            X_tr, y_tr = X_tr[pick], y_tr[pick]

        clf = classify_mod.train_classifiers(X_tr, y_tr, X_va, y_va, X_te, y_te)
        stats = build_train_stats(bundle, train_m)
        uids, Xp = profile_matrix(stats['profiles'])
        # drop users with too few ratings
        keep = [i for i, u in enumerate(uids) if stats['profiles'][u]['rating_count'] >= 5]
        uids = [uids[i] for i in keep]
        Xp = Xp[keep]
        clu = cluster_mod.train_clusters(uids, Xp, stats['profiles'], n_clusters=n_clusters)
        red = reduce_mod.train_reducers(uids, Xp, n_components=n_components, viz_dims=2, cluster_k=n_clusters)

        stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')
        analysis_version = 'analysis-' + hashlib.sha1(
            f"{manifest.get('clean_version')}-{stamp}".encode()).hexdigest()[:12]

        out = ANALYSIS / 'current'
        if out.exists():
            # keep previous pointer history lightly
            bak = ANALYSIS / f'archive-{stamp}'
            out.rename(bak)
        out.mkdir(parents=True)

        # strip heavy arrays before json report
        clf_public = {}
        for k, v in clf.items():
            model_version = f"{analysis_version}-{k}"
            v['model_version'] = model_version
            joblib.dump({'model': v['model'], 'threshold': v['threshold'], 'params': v['params'],
                         'algo': v['algo'], 'display_name': v['display_name'],
                         'metrics_validation': v['metrics_validation'],
                         'metrics_test': v['metrics_test'],
                         'model_version': model_version}, out / f'clf_{k}.joblib')
            clf_public[k] = {kk: v[kk] for kk in (
                'algo', 'display_name', 'params', 'threshold', 'metrics_validation',
                'metrics_test', 'train_seconds', 'model_version')}

        clu_public = {}
        for k, v in clu.items():
            model_version = f"{analysis_version}-{k}"
            v['model_version'] = model_version
            joblib.dump({kk: v[kk] for kk in v if kk != 'summaries'}, out / f'clu_{k}.joblib')
            # also store labels/summaries json for fast lookup without full unpickle of sklearn in some paths
            dump(out / f'clu_{k}_labels.json', {
                'labels': v['labels'], 'summaries': v['summaries'], 'metrics': v['metrics'],
                'params': v['params'], 'algo': v['algo'], 'display_name': v['display_name'],
                'model_version': model_version, 'supports_noise': v['supports_noise'],
            })
            clu_public[k] = {kk: v[kk] for kk in (
                'algo', 'display_name', 'params', 'metrics', 'train_seconds',
                'model_version', 'supports_noise', 'summaries')}

        red_public = {}
        for k, v in red.items():
            model_version = f"{analysis_version}-{k}"
            v['model_version'] = model_version
            joblib.dump({
                'model': v['model'], 'scaler': v['scaler'], 'params': v['params'],
                'algo': v['algo'], 'display_name': v['display_name'],
                'preprocess': v.get('preprocess'),
                'coords_2d': v['coords_2d'], 'cluster_compare': v['cluster_compare'],
                'labels_reduced_kmeans': v['labels_reduced_kmeans'],
                'explained_variance_ratio': v['explained_variance_ratio'],
                'cumulative_variance': v['cumulative_variance'],
                'original_dims': v['original_dims'], 'reduced_dims': v['reduced_dims'],
                'train_seconds': v['train_seconds'], 'memory_note': v['memory_note'],
                'model_version': model_version,
            }, out / f'red_{k}.joblib')
            dump(out / f'red_{k}_coords.json', {
                'coords_2d': v['coords_2d'],
                'labels_reduced_kmeans': v['labels_reduced_kmeans'],
                'cluster_compare': v['cluster_compare'],
                'explained_variance_ratio': v['explained_variance_ratio'],
                'cumulative_variance': v['cumulative_variance'],
                'original_dims': v['original_dims'],
                'reduced_dims': v['reduced_dims'],
                'algo': v['algo'], 'display_name': v['display_name'],
                'params': v['params'], 'train_seconds': v['train_seconds'],
                'preprocess': v.get('preprocess'),
                'memory_note': v['memory_note'], 'model_version': model_version,
            })
            red_public[k] = {kk: v[kk] for kk in (
                'algo', 'display_name', 'params', 'original_dims', 'reduced_dims',
                'explained_variance_ratio', 'cumulative_variance', 'cluster_compare',
                'train_seconds', 'memory_note', 'model_version', 'preprocess')}

        joblib.dump({'schema': schema, 'stats': {
            'global_avg': stats['global_avg'],
            'user_avg': stats['user_avg'],
            'movie_avg': stats['movie_avg'],
            'user_cnt': stats['user_cnt'],
            'movie_cnt': stats['movie_cnt'],
            'dim_names': stats['dim_names'],
            # profiles vectors not needed for classify; keep light profile meta
            'profiles_meta': {str(u): {
                'rating_count': p['rating_count'],
                'avg_rating': p['avg_rating'],
                'top_genres': p['top_genres'],
            } for u, p in stats['profiles'].items()},
        }}, out / 'features.joblib')

        # save profile vectors for potential re-cluster later
        joblib.dump({'user_ids': uids, 'X': Xp, 'dim_names': stats['dim_names']}, out / 'profiles.joblib')

        report = {
            'state': 'ready',
            'analysis_version': analysis_version,
            'clean_task_id': task_id,
            'clean_version': manifest.get('clean_version'),
            'rules_version': manifest.get('rules_version'),
            'T1': t1,
            'T2': t2,
            'split_policy': manifest.get('split_policy'),
            'created_at': now(),
            'train_events_used': int(len(X_tr)),
            'valid_events': int(valid_m.sum()),
            'test_events': int(test_m.sum()),
            'n_profile_users': len(uids),
            'algorithms': {
                'classification': list(clf_public.keys()),
                'clustering': list(clu_public.keys()),
                'reduction': list(red_public.keys()),
            },
            'classification': clf_public,
            'clustering': clu_public,
            'reduction': red_public,
            'limitations': [
                '分类特征仅使用事件时刻之前的历史统计与维表属性，不使用目标评分本身。',
                '分类训练为加速可对训练事件子采样，验证/测试指标仍在完整验证集/测试集上计算。',
                '用户画像与聚类/降维仅使用训练期（t≤T1）评分。',
                '层次聚类在子样本上拟合质心后回填全量用户，属于近似实现。',
                '未知用户/电影或训练期无历史时返回不可用，不编造预测。',
            ],
        }
        dump(out / 'report.json', report)
        _CACHE['models'] = None
        _CACHE['profiles'] = None
        return {'state': 'ready', 'analysis_version': analysis_version,
                'clean_task_id': task_id, 'clean_version': manifest.get('clean_version'),
                'report_path': str(out / 'report.json'),
                'classification': clf_public, 'clustering': {k: {kk: vv for kk, vv in v.items() if kk != 'summaries'}
                                                            for k, v in clu_public.items()},
                'reduction': red_public}


def _ensure_models():
    if _CACHE['models'] is not None:
        return _CACHE['models']
    d = analysis_dir()
    if not (d / 'report.json').exists():
        return None
    feat = joblib.load(d / 'features.joblib')
    models = {
        'features': feat,
        'classification': {},
        'clustering': {},
        'reduction': {},
        'report': json.loads((d / 'report.json').read_text(encoding='utf-8')),
    }
    for name in ('decision_tree', 'logistic_regression'):
        p = d / f'clf_{name}.joblib'
        if p.exists():
            models['classification'][name] = joblib.load(p)
    for name in ('kmeans', 'agglomerative'):
        p = d / f'clu_{name}_labels.json'
        if p.exists():
            models['clustering'][name] = json.loads(p.read_text(encoding='utf-8'))
    for name in ('pca', 'truncated_svd'):
        p = d / f'red_{name}_coords.json'
        if p.exists():
            models['reduction'][name] = json.loads(p.read_text(encoding='utf-8'))
    _CACHE['models'] = models
    return models


def classify_predict(user_id: int, movie_id: int, algo: str | None = None, timestamp: int | None = None):
    models = _ensure_models()
    if models is None:
        return {'state': 'unavailable', 'reason': '分析结果尚未生成'}
    task_id = models['report']['clean_task_id']
    problem = _clean_problem(task_id, verify_hash=False)
    if problem:
        return {'state': 'unavailable', 'reason': problem, 'user_id': user_id, 'movie_id': movie_id}
    try:
        bundle, manifest = _load_bundle(task_id)
    except Exception as error:
        return {'state': 'unavailable', 'reason': f'清洗数据不可用：{error}',
                'user_id': user_id, 'movie_id': movie_id}
    user = bundle['users'].get(int(user_id))
    movie = bundle['movies'].get(int(movie_id))
    if user is None:
        return {'state': 'unavailable', 'reason': f'未知 UserID={user_id}', 'user_id': user_id, 'movie_id': movie_id}
    if movie is None:
        return {'state': 'unavailable', 'reason': f'未知 MovieID={movie_id}', 'user_id': user_id, 'movie_id': movie_id}

    stats = models['features']['stats']
    schema = models['features']['schema']
    # Use train-period aggregates as prior-at-inference approximation when event time not supplied;
    # if timestamp given, recompute prior from ratings before t (still no future leakage).
    if timestamp is None:
        t_user_avg = stats['user_avg'].get(int(user_id), stats['global_avg'])
        t_movie_avg = stats['movie_avg'].get(int(movie_id), stats['global_avg'])
        t_user_cnt = int(stats['user_cnt'].get(int(user_id), 0))
        t_movie_cnt = int(stats['movie_cnt'].get(int(movie_id), 0))
        t_used = 'train_period_aggregate'
        t_value = None
    else:
        t = int(timestamp)
        u_sum = u_cnt = 0.0
        m_sum = m_cnt = 0.0
        uid, mid = int(user_id), int(movie_id)
        for i in range(len(bundle['timestamps'])):
            if bundle['timestamps'][i] >= t:
                continue
            if bundle['user_ids'][i] == uid:
                u_sum += float(bundle['ratings'][i]); u_cnt += 1
            if bundle['movie_ids'][i] == mid:
                m_sum += float(bundle['ratings'][i]); m_cnt += 1
        t_user_avg = (u_sum / u_cnt) if u_cnt else stats['global_avg']
        t_movie_avg = (m_sum / m_cnt) if m_cnt else stats['global_avg']
        t_user_cnt = int(u_cnt)
        t_movie_cnt = int(m_cnt)
        t_used = 'strict_before_timestamp'
        t_value = t

    if t_user_cnt == 0:
        when = '训练期' if timestamp is None else '该时刻之前'
        return {'state': 'unavailable',
                'reason': f'用户 {user_id} 在{when}无可用评分（历史不足或不存在），不生成预测',
                'user_id': user_id, 'movie_id': movie_id, 'feature_time_mode': t_used}
    if t_movie_cnt == 0:
        when = '训练期' if timestamp is None else '该时刻之前'
        return {'state': 'unavailable',
                'reason': f'电影 {movie_id} 在{when}无可用评分（历史不足），不生成预测',
                'user_id': user_id, 'movie_id': movie_id, 'feature_time_mode': t_used}

    x = vectorize_event(user, movie, stats, schema, t_user_avg, t_movie_avg, t_user_cnt)
    algos = list(models['classification'].keys()) if not algo else [algo]
    if algo and algo not in models['classification']:
        return {'state': 'unavailable', 'reason': f'未知分类算法 {algo}，可选：{list(models["classification"])}'}
    if not algos:
        return {'state': 'unavailable', 'reason': '分类模型文件缺失，无法预测'} 

    preds = []
    for name in algos:
        entry = models['classification'][name]
        # wrap for predict_one
        wrapped = {
            'algo': entry['algo'],
            'display_name': entry['display_name'],
            'model': entry['model'],
            'threshold': entry['threshold'],
            'params': entry['params'],
            'metrics_validation': entry['metrics_validation'],
            'model_version': entry['model_version'],
        }
        preds.append(classify_mod.predict_one(wrapped, x))

    return {
        'state': 'ok',
        'user_id': int(user_id),
        'movie_id': int(movie_id),
        'movie_title': movie['title'],
        'movie_genres': movie['genres'],
        'feature_time_mode': t_used,
        'timestamp': t_value,
        'analysis_version': models['report']['analysis_version'],
        'clean_version': models['report']['clean_version'],
        'predictions': preds,
        'compare': len(preds) > 1,
    }


def cluster_lookup(user_id: int | None = None, algo: str | None = None, user_ids: list | None = None,
                   n_clusters: int | None = None):
    models = _ensure_models()
    if models is None:
        return {'state': 'unavailable', 'reason': '分析结果尚未生成'}
    algos = list(models['clustering'].keys()) if not algo else [algo]
    if algo and algo not in models['clustering']:
        return {'state': 'unavailable', 'reason': f'未知聚类算法 {algo}，可选：{list(models["clustering"])}'}

    targets = []
    if user_id is not None:
        targets = [int(user_id)]
    elif user_ids:
        targets = [int(x) for x in user_ids][:50]
    else:
        return {'state': 'unavailable', 'reason': '需要提供 user_id 或 user_ids'}

    custom = n_clusters is not None
    if custom:
        try:
            k = int(n_clusters)
        except (TypeError, ValueError):
            return {'state': 'unavailable', 'reason': f'簇数必须为整数：{n_clusters}'}
        if not 2 <= k <= 12:
            return {'state': 'unavailable', 'reason': f'簇数需在 2–12 之间，收到 {k}'}
        profiles = _ensure_profiles()
        if profiles is None:
            return {'state': 'unavailable', 'reason': '训练期画像缺失，无法按指定簇数重算'}
        meta = models['features']['stats'].get('profiles_meta') or {}
        prof = {int(u): meta[str(int(u))] for u in profiles['user_ids'] if str(int(u)) in meta}
        entries = {}
        for name in algos:
            entry = cluster_mod.fit_one(profiles['user_ids'], profiles['X'], prof, name, k)
            entry['model_version'] = f"{models['report']['analysis_version']}-{name}-k{k}-ondemand"
            entries[name] = entry
    else:
        entries = models['clustering']

    out = []
    for name in algos:
        entry = entries[name]
        rows = [cluster_mod.lookup_user(entry, uid) for uid in targets]
        out.append({
            'algo': entry['algo'],
            'display_name': entry['display_name'],
            'model_version': entry['model_version'],
            'params': entry['params'],
            'metrics': entry['metrics'],
            'supports_noise': entry.get('supports_noise', False),
            'results': rows,
            'group_catalog': entry.get('summaries', [])[:12],
        })
    return {
        'state': 'ok',
        'analysis_version': models['report']['analysis_version'],
        'clean_version': models['report']['clean_version'],
        'algorithms': out,
        'compare': len(out) > 1,
        'on_demand': custom,
    }


def profile_lookup(user_id: int):
    models = _ensure_models()
    if models is None:
        return {'state': 'unavailable', 'reason': '分析结果尚未生成'}
    profiles = _ensure_profiles()
    if profiles is None:
        return {'state': 'unavailable', 'reason': '训练期画像缺失'}
    uids = [int(u) for u in profiles['user_ids']]
    try:
        idx = uids.index(int(user_id))
    except ValueError:
        return {'state': 'unavailable',
                'reason': f'用户 {user_id} 不在训练期画像中（训练期评分不足或不存在）'}
    meta = (models['features']['stats'].get('profiles_meta') or {}).get(str(int(user_id)), {})
    names = list(profiles.get('dim_names') or [])
    values = [float(v) for v in profiles['X'][idx]]
    return {
        'state': 'ok',
        'user_id': int(user_id),
        'analysis_version': models['report']['analysis_version'],
        'rating_count': meta.get('rating_count'),
        'avg_rating': meta.get('avg_rating'),
        'top_genres': meta.get('top_genres') or [],
        'dimensions': [{'name': n, 'value': v} for n, v in zip(names, values)],
    }


def reduce_lookup(user_ids: list | None = None, algo: str | None = None, limit: int = 80,
                  n_components: int | None = None, variance_threshold: float | None = None,
                  cluster_algo: str | None = None, n_clusters: int | None = None):
    models = _ensure_models()
    if models is None:
        return {'state': 'unavailable', 'reason': '分析结果尚未生成'}
    algos = list(models['reduction'].keys()) if not algo else [algo]
    if algo and algo not in models['reduction']:
        return {'state': 'unavailable', 'reason': f'未知降维算法 {algo}，可选：{list(models["reduction"])}'}

    custom = any(v is not None for v in (n_components, variance_threshold, cluster_algo, n_clusters))
    if custom:
        if n_components is not None and not (2 <= int(n_components) <= 23):
            return {'state': 'unavailable', 'reason': f'n_components={n_components} 无效，需在 2~23 之间'}
        if variance_threshold is not None and not (0.0 < float(variance_threshold) < 1.0):
            return {'state': 'unavailable', 'reason': f'variance_threshold={variance_threshold} 无效，需在 (0,1) 之间'}
        if n_clusters is not None and not (2 <= int(n_clusters) <= 12):
            return {'state': 'unavailable', 'reason': f'n_clusters={n_clusters} 无效，需在 2~12 之间'}
        if cluster_algo is not None and cluster_algo not in ('kmeans', 'agglomerative'):
            return {'state': 'unavailable', 'reason': f'未知对照聚类算法 {cluster_algo}，可选 kmeans/agglomerative'}
        profiles = _ensure_profiles()
        if profiles is None:
            return {'state': 'unavailable', 'reason': '用户画像矩阵缺失，无法按需降维'}
        entries = {}
        for name in algos:
            e = reduce_mod.reduce_on_demand(
                profiles['user_ids'], profiles['X'], name,
                n_components=n_components, variance_threshold=variance_threshold,
                cluster_algo=cluster_algo or 'kmeans', n_clusters=int(n_clusters or 6))
            e['model_version'] = models['report']['analysis_version'] + '-' + name + '-ondemand'
            entries[name] = e
    else:
        entries = models['reduction']

    if not user_ids:
        # sample from available coords
        sample_algo = algos[0]
        coords = entries[sample_algo]['coords_2d']
        user_ids = [int(u) for u in list(coords.keys())[: int(limit)]]
    else:
        user_ids = [int(x) for x in user_ids][: int(limit)]

    out = []
    for name in algos:
        out.append(reduce_mod.lookup_users(entries[name], user_ids))
    return {
        'state': 'ok',
        'analysis_version': models['report']['analysis_version'],
        'clean_version': models['report']['clean_version'],
        'algorithms': out,
        'compare': len(out) > 1,
        'on_demand': custom,
    }


def _ensure_profiles():
    if _CACHE['profiles'] is not None:
        return _CACHE['profiles']
    p = analysis_dir() / 'profiles.joblib'
    if not p.exists():
        return None
    _CACHE['profiles'] = joblib.load(p)
    return _CACHE['profiles']


def get_report():
    models = _ensure_models()
    if models is None:
        return {'state': 'unavailable', 'reason': '分析结果尚未生成'}
    return models['report']


def list_artifacts():
    st = analysis_status()
    if st.get('state') != 'ready':
        return st
    d = analysis_dir()
    files = sorted(p.name for p in d.iterdir() if p.is_file())
    return {**st, 'files': files}
