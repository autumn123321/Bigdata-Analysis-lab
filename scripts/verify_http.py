"""Check status honesty and local HTTP boundaries without launching jobs."""
import json
from pathlib import Path
import urllib.request
import urllib.error

base='http://localhost:8765'
def request(path,body=None,headers=None):
    h={'Content-Type':'application/json'}; h.update(headers or {})
    req=urllib.request.Request(base+path,data=None if body is None else json.dumps(body).encode(),headers=h)
    try:
        with urllib.request.urlopen(req,timeout=10) as r:return r.status,json.load(r)
    except urllib.error.HTTPError as e:return e.code,json.load(e)

checks=[]
code,health=request('/api/health');assert code==200
assert 'LLM_API_KEY' not in json.dumps(health)
checks.append('health does not expose API key')
code,_=request('/api/download?id=bad&file=.env');assert code==400
checks.append('secret download rejected')
code,_=request('/api/task?id=../../.env');assert code==400
checks.append('invalid task path rejected')
code,_=request('/api/chat',{'message':'test'},{'Origin':'https://example.invalid'});assert code==403
checks.append('cross-origin POST rejected')
if not health['model_configured']:
    code,result=request('/api/chat',{'message':'请清洗数据'})
    assert code==503 and '模型尚未配置' in result['error']
    checks.append('missing model returns explicit failure')
_,tasks=request('/api/tasks')
for task in tasks:
    if task['state']=='failed':
        code,_=request('/api/report?id='+task['task_id']);assert code==409
        checks.append('failed task has no fabricated report');break
evidence={'passed':True,'checks':checks}
root=Path(__file__).resolve().parents[1]
(root/'runtime/http-verification.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(evidence,ensure_ascii=False,indent=2))
