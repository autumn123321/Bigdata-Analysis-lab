"""OpenAI-compatible Chat Completions tool loop (governance + analysis)."""
import json
import os
import threading
import urllib.error
import urllib.request
import pipeline
import graph_api
from ml import registry as analysis

def settings():
    values={}
    path=pipeline.ROOT/'.env'
    if path.exists():
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            if '=' in line and not line.lstrip().startswith('#'):
                key,value=line.split('=',1); values[key.strip()]=value.strip().strip('"').strip("'")
    config = {k:os.environ.get(k) or values.get(k,'') for k in ('LLM_BASE_URL','LLM_MODEL','LLM_API_KEY')}
    if (os.environ.get('LLM_DISABLE_THINKING') or values.get('LLM_DISABLE_THINKING')) == '1':
        config['LLM_DISABLE_THINKING'] = '1'
    return config

def tool(name,description,properties=None,required=None):
    return {'type':'function','function':{'name':name,'description':description,
      'parameters':{'type':'object','properties':properties or {},'required':required or [],'additionalProperties':False}}}

ID={'task_id':{'type':'string','description':'真实任务标识，来自 start_pipeline 或任务列表'}}
USER={'user_id':{'type':'integer','description':'MovieLens UserID'}}
MOVIE={'movie_id':{'type':'integer','description':'MovieLens MovieID'}}
ALGO_CLF={'algo':{'type':'string','enum':['decision_tree','logistic_regression'],
                  'description':'可选。不传则同时调用决策树与逻辑回归对照'}}
ALGO_CLU={'algo':{'type':'string','enum':['kmeans','agglomerative'],
                  'description':'可选。不传则两种聚类算法对照'}}
ALGO_RED={'algo':{'type':'string','enum':['pca','truncated_svd'],
                  'description':'可选。不传则两种降维算法对照'}}

TOOLS=[
    tool('start_pipeline','以登记的默认数据、清洗规则和评分配置启动完整 Hadoop 流程。仅用户明确要求清洗或运行时调用。'),
    tool('get_task','查询指定任务真实状态与失败原因',ID,['task_id']),
    tool('get_report','读取已完成清洗任务的五维分数、处置计数、异常示例、版本和评价局限',ID,['task_id']),
    tool('get_rules','读取登记的默认清洗评分配置。此工具不能修改规则。'),
    tool('list_tasks','列出最近清洗任务，避免虚构标识'),
    tool('get_events','读取指定清洗任务的异常处置证据，最多 30 条',
         dict(ID,table={'type':'string','enum':['users','movies','ratings','all']}),['task_id','table']),
    tool('train_analysis',
         '基于最近（或指定）已完成清洗快照训练分类/聚类/降维模型并登记版本。耗时任务，启动后告知状态，不要编造指标。',
         {'clean_task_id':{'type':'string','description':'可选，迭代一完成任务 ID'}},
         []),
    tool('get_analysis_status','查询分析模型是否已训练、版本与可用算法'),
    tool('get_analysis_report','读取已登记的分析报告（验证指标、参数、局限）。未训练则返回不可用。'),
    tool('classify_high_rating',
         '预测用户对电影是否会打出不低于 4 分。未指定算法时同时返回决策树与逻辑回归对照。未知 ID 返回不可用。',
         {**USER,**MOVIE,**ALGO_CLF,
          'timestamp':{'type':'integer','description':'可选。评分事件 Unix 时间戳；提供则只用该时刻之前历史'}},
         ['user_id','movie_id']),
    tool('cluster_users',
         '查询用户群体归属。未指定算法时 K-Means 与层次聚类对照。可查单个 user_id 或 user_ids 列表；'
         '可指定 n_clusters（2~12）按需重算，未指定则使用登记结果（k=6）。',
         {**ALGO_CLU,**USER,
          'user_ids':{'type':'array','items':{'type':'integer'},'description':'可选，最多 50 个用户'},
          'n_clusters':{'type':'integer','description':'可选，簇数 2~12；指定则按需重算'}},
         []),
    tool('reduce_users',
         '用户画像降维坐标、信息保留与压缩前后聚类对照。未指定算法时 PCA 与 TruncatedSVD 对照。'
         '可指定目标维数 n_components 或信息保留阈值 variance_threshold（二选一，同时给定时以阈值为准），'
         '以及对照聚类 cluster_algo 与 n_clusters；指定任一参数则按需重算，未指定则使用登记结果（8 维 + KMeans k=6）。',
         {**ALGO_RED,
          'user_ids':{'type':'array','items':{'type':'integer'},'description':'可选用户集合；默认抽样'},
          'limit':{'type':'integer','description':'默认抽样上限，默认 80'},
          'n_components':{'type':'integer','description':'可选，目标维数 2~23'},
          'variance_threshold':{'type':'number','description':'可选，信息保留阈值 (0,1)，如 0.9'},
          'cluster_algo':{'type':'string','enum':['kmeans','agglomerative'],
                          'description':'可选，对照聚类算法，默认 kmeans'},
          'n_clusters':{'type':'integer','description':'可选，对照聚类簇数 2~12，默认 6'}},
         []),
]

TOOLS.extend(graph_api.schemas(tool))
GRAPH_NAMES = {entry['function']['name'] for entry in graph_api.schemas(tool)}

SYSTEM='''你是 MovieLens 数据治理与分析 Agent。用中文回答。
必须根据工具实际结果陈述事实，不编造分数、预测、群体或任务成功。

【迭代一·清洗】
用户明确要求清洗和评估时，调用 start_pipeline，一次即可，然后告知真实任务标识并结束本轮；不要连续 get_task 等待。
追问清洗结果时先 get_report / get_events。Accurate 是合法性代理分；Up-to-date 是历史参照近期占比。

【迭代二·分析】
分类：预测评分是否 ≥4。算法 decision_tree / logistic_regression；用户未指定算法时调用 classify_high_rating 且不传 algo，以获得对照。
聚类：kmeans / agglomerative；未指定则对照。可指定 n_clusters（2~12）按需重算；未指定使用登记结果（k=6）。
降维：pca / truncated_svd；未指定则对照，并说明信息保留与聚类对照指标。用户可指定目标维数、信息保留阈值或对照聚类算法与簇数；未指定时使用登记结果（8 维 + KMeans k=6）。
若分析未训练，先说明并询问是否 train_analysis；不要编造指标。
未知 UserID/MovieID、历史不足、模型缺失时如实返回工具中的 unavailable 原因。

【迭代三·图谱】用 graph_status 查构建状态，用户要求构建时用 build_graph。查实体、评分和来源用 explore_graph。
请求推荐时必须实际调用 recommend_content 和 recommend_item_cf；社区调用 community_kmeans 和 community_ward；
链接排名调用 link_pagerank 和 link_random_walk。用户点名一种时仅运行所选算法。每对工具传入相同目标、范围与排除条件，
恐怖片对应 Horror。追问要沿用上文的用户、范围和图谱版本；数据不可用时说明原因。仅比较同一 graph_version 的结果。
每个算法点出一项结果及证据、指标与局限。以工具结果卡展示完整名单。链接分数表示访问概率。
回答具体数字时带上 graph_version / model_version / analysis_version / clean_version 或任务标识。区分预测、统计描述与可验证结论。'''

CHAT_CANCEL=threading.Event()
_TRAIN_LOCK=threading.Lock()
_TRAIN_STATE={'running':False,'result':None,'error':None}

class ChatCancelled(RuntimeError):
    pass

def _start_train(clean_task_id=None):
    if not _TRAIN_LOCK.acquire(blocking=False):
        return {'state':'running','reason':'已有训练任务在进行'}
    if _TRAIN_STATE['running']:
        _TRAIN_LOCK.release()
        return {'state':'running','reason':'已有训练任务在进行'}
    _TRAIN_STATE.update(running=True,result=None,error=None)
    _TRAIN_LOCK.release()

    def work():
        try:
            result=analysis.train_all(clean_task_id)
            _TRAIN_STATE['result']=result
        except Exception as e:
            _TRAIN_STATE['error']=str(e)
        finally:
            _TRAIN_STATE['running']=False
    threading.Thread(target=work,daemon=True).start()
    return {'state':'started','message':'已在后台开始训练分析模型，请稍后 get_analysis_status / get_analysis_report。'}

def analysis_state():
    st = analysis.analysis_status()
    if _TRAIN_STATE['running']:
        st = {**st, 'training': 'running'}
    elif _TRAIN_STATE['error']:
        st = {**st, 'training': 'failed', 'training_error': _TRAIN_STATE['error']}
    elif _TRAIN_STATE['result']:
        st = {**st, 'training': 'completed', 'last_train': {
            'analysis_version': _TRAIN_STATE['result'].get('analysis_version'),
            'state': _TRAIN_STATE['result'].get('state'),
            'reason': _TRAIN_STATE['result'].get('reason')}}
    return st


def dispatch(name,args,request):
    if name in GRAPH_NAMES:
        return graph_api.invoke(name,args)
    if name=='start_pipeline':
        if args: raise ValueError('仅支持登记的默认配置')
        return pipeline.launch(request)
    if name=='list_tasks': return pipeline.tasks()[:10]
    if name=='get_rules': return json.loads((pipeline.ROOT/'config/rules.json').read_text(encoding='utf-8'))
    if name=='train_analysis':
        return _start_train(args.get('clean_task_id'))
    if name=='get_analysis_status':
        return analysis_state()
    if name=='get_analysis_report':
        return analysis.get_report()
    if name=='classify_high_rating':
        return analysis.classify_predict(
            int(args['user_id']), int(args['movie_id']),
            algo=args.get('algo'), timestamp=args.get('timestamp'))
    if name=='cluster_users':
        return analysis.cluster_lookup(
            user_id=args.get('user_id'), algo=args.get('algo'),
            user_ids=args.get('user_ids'), n_clusters=args.get('n_clusters'))
    if name=='reduce_users':
        return analysis.reduce_lookup(
            user_ids=args.get('user_ids'), algo=args.get('algo'), limit=args.get('limit') or 80,
            n_components=args.get('n_components'), variance_threshold=args.get('variance_threshold'),
            cluster_algo=args.get('cluster_algo'), n_clusters=args.get('n_clusters'))
    task_id=args['task_id']
    if name=='get_task': return pipeline.status(task_id)
    if name=='get_report':
        s=pipeline.status(task_id)
        if s['state']!='completed': return {'status':s,'report':None}
        return json.loads((pipeline.run_path(task_id)/'report.json').read_text(encoding='utf-8'))
    if name=='get_events':
        if args['table'] not in ('all','users','movies','ratings'): raise ValueError('Unknown table')
        p=pipeline.run_path(task_id)/'events.jsonl'
        if not p.exists(): return {'state':'not_generated','events':[]}
        result=[]
        with p.open(encoding='utf-8') as f:
            for line in f:
                row=json.loads(line)
                if args['table']=='all' or row['table']==args['table']: result.append(row)
                if len(result)>=30: break
        return {'events':result,'limit':30,'note':'最多返回前 30 条；完整记录可下载。'}
    raise ValueError('Unknown tool')

def chat(messages,request,current_task=None):
    cfg=settings()
    if not all(cfg.values()): raise RuntimeError('模型尚未配置：请在 lab2/.env 填写地址、模型名和密钥。Hadoop/分析工具不受影响。')
    if not cfg['LLM_BASE_URL'].startswith(('https://','http://localhost:','http://127.0.0.1:')):
        raise ValueError('远程模型地址必须使用 HTTPS')
    CHAT_CANCEL.clear()
    working=[{'role':'system','content':SYSTEM+'\n当前页面任务：'+str(current_task)}]+messages+[{'role':'user','content':request}]
    trace=[]; new_task=None; finish_turn=False
    allowed={t['function']['name'] for t in TOOLS}
    for step in range(8):
        if CHAT_CANCEL.is_set():
            if new_task:
                return {'reply':'已暂停。Hadoop 任务 '+new_task+' 已请求停止，请以右侧任务状态为准。',
                        'messages':working[1:],'trace':trace,'task_id':new_task}
            raise ChatCancelled('用户已暂停当前对话请求')
        payload = {'model':cfg['LLM_MODEL'],'messages':working,'tools':TOOLS,
                   'tool_choice':'none' if finish_turn or step==7 else 'auto',
                   'max_tokens':4096}
        if cfg.get('LLM_DISABLE_THINKING') == '1':
            payload['thinking'] = {'type':'disabled'}
        body=json.dumps(payload,ensure_ascii=False).encode('utf-8')
        req=urllib.request.Request(cfg['LLM_BASE_URL'].rstrip('/')+'/chat/completions',data=body,
           headers={'Authorization':'Bearer '+cfg['LLM_API_KEY'],'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(req,timeout=120) as response: result=json.load(response)
        except urllib.error.HTTPError as e:
            if new_task:
                return {'reply':'Hadoop 任务已启动：'+new_task+'。模型后续回复失败（HTTP '+str(e.code)+'），请以右侧真实任务状态为准。',
                        'messages':working[1:],'trace':trace,'task_id':new_task}
            raise RuntimeError('模型服务返回 HTTP '+str(e.code)+'，请核对地址、模型名、权限和余额。') from None
        except urllib.error.URLError:
            if new_task:
                return {'reply':'Hadoop 任务已启动：'+new_task+'。模型后续连接失败，请以右侧真实任务状态为准。',
                        'messages':working[1:],'trace':trace,'task_id':new_task}
            raise RuntimeError('无法连接模型服务，请检查网络与服务地址。') from None
        if CHAT_CANCEL.is_set():
            if new_task:
                return {'reply':'已暂停。Hadoop 任务 '+new_task+' 已请求停止，请以右侧任务状态为准。',
                        'messages':working[1:],'trace':trace,'task_id':new_task}
            raise ChatCancelled('用户已暂停当前对话请求')
        message=result['choices'][0]['message']
        message={k:message[k] for k in ('role','content','tool_calls') if k in message}
        working.append(message)
        calls=message.get('tool_calls') or []
        if not calls:
            return {'reply':message.get('content') or '模型未返回文本。','messages':working[1:], 'trace':trace,'task_id':new_task or current_task}
        for call in calls:
            name=call['function']['name']
            try:
                if name not in allowed: raise ValueError('工具未登记')
                args=json.loads(call['function']['arguments'] or '{}')
                evidence=dispatch(name,args,request)
                if name=='start_pipeline':
                    new_task=evidence['task_id']; finish_turn=True
                elif name=='train_analysis':
                    finish_turn=True
                elif name=='get_task' and evidence.get('state') in ('queued','running'):
                    finish_turn=True
            except Exception as e: evidence={'error':str(e)}
            # trim huge payloads for model context
            evidence_for_model=evidence
            if name in GRAPH_NAMES:
                evidence_for_model=graph_api.model_view(name,evidence)
            if isinstance(evidence,dict) and name=='get_analysis_report':
                evidence_for_model={k:evidence[k] for k in evidence if k not in ('clustering',)}
                if 'clustering' in evidence:
                    evidence_for_model['clustering']={
                        k:{kk:vv for kk,vv in v.items() if kk!='summaries'}
                        for k,v in evidence['clustering'].items()}
            if isinstance(evidence,dict) and name=='reduce_users':
                slim=[]
                for block in evidence.get('algorithms') or []:
                    b=dict(block)
                    pts=b.get('points') or []
                    b['points']=pts[:30]
                    b['points_truncated']=len(pts)>30
                    slim.append(b)
                evidence_for_model={**evidence,'algorithms':slim}
            trace.append({'tool':name,'arguments':call['function']['arguments'],'result':evidence,'time':pipeline.now()})
            working.append({'role':'tool','tool_call_id':call['id'],
                            'content':json.dumps(evidence_for_model,ensure_ascii=False)[:120000]})
    if new_task:
        return {'reply':'Hadoop 任务已启动：'+new_task+'。模型工具调用达到上限，已停止模型轮询；网页继续显示真实执行进度。',
                'messages':working[1:],'trace':trace,'task_id':new_task}
    raise RuntimeError('模型连续调用工具超过上限，已停止；请查看任务列表或分析状态。')
