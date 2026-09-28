"""Opt-in live model verification through the local app, using no credentials here."""
import json
from pathlib import Path
import urllib.request

root=Path(__file__).resolve().parents[1]
base='http://localhost:8765'
with urllib.request.urlopen(base+'/api/tasks') as response: tasks=json.load(response)
task=next(t['task_id'] for t in tasks if t['state']=='completed')
session=None; evidence=[]
prompts=[
 ('get_report','请读取当前任务的真实报告，简短说明：四项指标100分是否证明数据真实？有多少条隔离、去重、修复？时效性为什么变化？请给出实际分子分母。不要启动新任务。'),
 ('get_events','请调用 get_events 查询当前任务 ratings 表，给出两条真实隔离记录及其原因。隔离是否意味着已经修复？不要启动新任务。')]
for expected,prompt in prompts:
    payload={'message':prompt,'task_id':task}
    if session: payload['session_id']=session
    req=urllib.request.Request(base+'/api/chat',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=180) as response: result=json.load(response)
    session=result['session_id']
    if expected not in result['tools']: raise RuntimeError('Model did not call '+expected)
    if 'start_pipeline' in result['tools']: raise RuntimeError('Read-only follow-up unexpectedly started a job')
    evidence.append({'prompt':prompt,'response':result})
    print(json.dumps({'tools':result['tools'],'reply':result['reply']},ensure_ascii=True))
out={'passed':True,'task_id':task,'session_id':session,'checks':evidence}
(root/'runtime/live-agent-verification.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
