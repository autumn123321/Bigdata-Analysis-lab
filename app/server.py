"""Local teaching application. No external web dependencies."""
import json
import mimetypes
from pathlib import Path
import re
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlparse,parse_qs

# ensure app/ is on path for ml package when launched as python app/server.py
sys.path.insert(0, str(Path(__file__).resolve().parent))

import agent
import pipeline
import graph_api
from ml import registry as analysis

SESSIONS=pipeline.ROOT/'runtime/sessions'; SESSIONS.mkdir(exist_ok=True)
CHAT_LOCK=threading.Lock()

class Handler(BaseHTTPRequestHandler):
    def json(self,data,status=200):
        payload=json.dumps(data,ensure_ascii=False).encode('utf-8')
        self.send_response(status); self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Cache-Control','no-store'); self.end_headers(); self.wfile.write(payload)

    def do_GET(self):
        try:
            parsed=urlparse(self.path); path=parsed.path; query=parse_qs(parsed.query)
            if path=='/api/health':
                cfg=agent.settings()
                a=analysis.analysis_status()
                return self.json({'service':'ready','model_configured':all(cfg.values()),'model':cfg['LLM_MODEL'],
                                  'engine':'Hadoop Streaming / YARN + sklearn analysis',
                                  'analysis':a,
                                  'rules':json.loads((pipeline.ROOT/'config/rules.json').read_text())})
            if path=='/api/tasks': return self.json(pipeline.tasks())
            if path=='/api/graph/status':
                return self.json(graph_api.invoke('graph_status',{}))
            if path=='/api/task': return self.json(pipeline.status(query['id'][0]))
            if path=='/api/report':
                p=pipeline.run_path(query['id'][0])/'report.json'
                if not p.exists(): return self.json({'error':'报告尚未生成'},409)
                return self.json(json.loads(p.read_text(encoding='utf-8')))
            if path=='/api/analysis/status':
                return self.json(agent.analysis_state())
            if path=='/api/analysis/report':
                r=analysis.get_report()
                if r.get('state')=='unavailable': return self.json(r,409)
                return self.json(r)
            if path=='/api/analysis/classify':
                uid=int(query['user_id'][0]); mid=int(query['movie_id'][0])
                algo=query.get('algo',[None])[0]
                ts=query.get('timestamp',[None])[0]
                ts=int(ts) if ts not in (None,'') else None
                return self.json(analysis.classify_predict(uid,mid,algo=algo,timestamp=ts))
            if path=='/api/analysis/cluster':
                uid=query.get('user_id',[None])[0]
                algo=query.get('algo',[None])[0]
                nk=query.get('n_clusters',[None])[0]
                return self.json(analysis.cluster_lookup(
                    user_id=int(uid) if uid else None, algo=algo,
                    n_clusters=int(nk) if nk not in (None,'') else None))
            if path=='/api/analysis/profile':
                uid=query.get('user_id',[None])[0]
                if uid in (None,''):
                    return self.json({'state':'unavailable','reason':'需要提供 user_id'}, 400)
                return self.json(analysis.profile_lookup(int(uid)))
            if path=='/api/analysis/reduce':
                algo=query.get('algo',[None])[0]
                limit=int(query.get('limit',['80'])[0])
                nc=query.get('n_components',[None])[0]
                vt=query.get('variance_threshold',[None])[0]
                ca=query.get('cluster_algo',[None])[0]
                nk=query.get('n_clusters',[None])[0]
                return self.json(analysis.reduce_lookup(algo=algo, limit=limit,
                    n_components=int(nc) if nc not in (None,'') else None,
                    variance_threshold=float(vt) if vt not in (None,'') else None,
                    cluster_algo=ca or None,
                    n_clusters=int(nk) if nk not in (None,'') else None))
            if path=='/api/download':
                name=query['file'][0]
                allowed={'report.json','report.md','manifest.json','execution.json','events.jsonl','hadoop.log','jobs.json','rules.json',
                         'clean/users.dat','clean/movies.dat','clean/ratings.dat'}
                if name not in allowed: return self.json({'error':'不允许下载此文件'},400)
                p=pipeline.run_path(query['id'][0])/name
                if not p.is_file(): return self.json({'error':'文件尚未生成'},404)
                self.send_response(200); self.send_header('Content-Type','application/octet-stream')
                self.send_header('Content-Disposition','attachment; filename="'+p.name+'"'); self.end_headers()
                with p.open('rb') as f:
                    while True:
                        chunk=f.read(65536)
                        if not chunk: break
                        self.wfile.write(chunk)
                return
            if path=='/api/analysis/download':
                name=query.get('file',['report.json'])[0]
                allowed={'report.json','features.joblib','profiles.joblib',
                         'clf_decision_tree.joblib','clf_logistic_regression.joblib',
                         'clu_kmeans_labels.json','clu_agglomerative_labels.json',
                         'red_pca_coords.json','red_truncated_svd_coords.json'}
                if name not in allowed: return self.json({'error':'不允许下载此文件'},400)
                p=analysis.analysis_dir()/name
                if not p.is_file(): return self.json({'error':'文件尚未生成'},404)
                self.send_response(200); self.send_header('Content-Type','application/octet-stream')
                self.send_header('Content-Disposition','attachment; filename="'+p.name+'"'); self.end_headers()
                self.wfile.write(p.read_bytes())
                return
            if path not in ('/','/index.html','/style.css','/ui.js','/graph.js'): return self.json({'error':'Not found'},404)
            p=Path(__file__).parent/('index.html' if path=='/' else path[1:])
            self.send_response(200); self.send_header('Content-Type',(mimetypes.guess_type(str(p))[0] or 'text/plain')+'; charset=utf-8')
            self.send_header('Cache-Control','no-cache')
            self.end_headers(); self.wfile.write(p.read_bytes())
        except (KeyError,ValueError,FileNotFoundError) as e: self.json({'error':str(e)},400)

    def do_POST(self):
        origin=self.headers.get('Origin')
        if origin and urlparse(origin).netloc!=self.headers.get('Host'):
            return self.json({'error':'Cross-origin requests are not permitted'},403)
        try:
            length=int(self.headers.get('Content-Length','0'))
            if length>64000: return self.json({'error':'请求过长'},413)
            data=json.loads(self.rfile.read(length) or b'{}')
            if self.path=='/api/graph/tool':
                name=data.get('tool')
                if name not in agent.GRAPH_NAMES: return self.json({'error':'未登记的图谱工具'},400)
                return self.json(graph_api.invoke(name,data.get('args',{})))
            if self.path=='/api/run': return self.json(pipeline.launch('Direct integration tool invocation'))
            if self.path=='/api/analysis/train':
                return self.json(agent.dispatch('train_analysis',{
                    'clean_task_id':data.get('clean_task_id')}, 'api-train'))
            if self.path=='/api/cancel':
                agent.CHAT_CANCEL.set()
                tid=data.get('task_id') or None
                if tid is not None and tid!='':
                    if not re.fullmatch(r'[0-9]{8}T[0-9]{6}-[a-f0-9]{8}',str(tid)): raise ValueError('Invalid task ID')
                result=pipeline.cancel(tid)
                return self.json({'ok':True,'chat_cancel':True,**result})
            if self.path!='/api/chat': return self.json({'error':'Not found'},404)
            request=data.get('message','').strip()
            if not request or len(request)>4000: raise ValueError('请输入 1～4000 字符的请求')
            session=data.get('session_id') or uuid.uuid4().hex
            if not re.fullmatch('[a-f0-9]{32}',session): raise ValueError('Invalid session')
            if not CHAT_LOCK.acquire(blocking=False): return self.json({'error':'Agent 正在处理请求，请稍后再试'},409)
            try:
                p=SESSIONS/(session+'.json')
                history=json.loads(p.read_text(encoding='utf-8')) if p.exists() else {'messages':[],'trace':[]}
                result=agent.chat(history['messages'],request,data.get('task_id'))
                pipeline.dump(p,{'messages':result['messages'],'trace':history['trace']+result['trace']})
                return self.json({'reply':result['reply'],'session_id':session,'task_id':result['task_id'],
                                  'tools':[x['tool'] for x in result['trace']],
                                  'graph_results':[{'tool':x['tool'],'result':x['result']} for x in result['trace']
                                                   if x['tool'] in agent.GRAPH_NAMES]})
            except agent.ChatCancelled as e:
                return self.json({'reply':str(e),'session_id':session,'task_id':data.get('task_id'),'tools':[],'cancelled':True})
            finally: CHAT_LOCK.release()
        except Exception as e: self.json({'error':str(e)},503)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--bind',default='0.0.0.0')
    parser.add_argument('--port',type=int,default=8765)
    options=parser.parse_args()
    pipeline.recover()
    ThreadingHTTPServer((options.bind,options.port),Handler).serve_forever()
