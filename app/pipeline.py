"""Orchestrate real HDFS/YARN jobs; never calculate substitute local scores."""
import datetime
import glob
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import uuid

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/'runtime'/'runs'
RUNS.mkdir(parents=True,exist_ok=True)
LOCK=threading.Lock()
CANCELLED=set()

def dump(path,data):
    path=Path(path)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    temp.replace(path)

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()

def run_path(task_id):
    if not re.fullmatch(r'[0-9]{8}T[0-9]{6}-[a-f0-9]{8}',task_id): raise ValueError('Invalid task ID')
    return RUNS/task_id

def status(task_id):
    return json.loads((run_path(task_id)/'status.json').read_text(encoding='utf-8'))

def tasks():
    return [json.loads(p.read_text(encoding='utf-8')) for p in sorted(RUNS.glob('*/status.json'),reverse=True)]

def update(folder,**values):
    p=folder/'status.json'
    s=json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}
    s.update(values,updated_at=now())
    dump(p,s)

def cancel(task_id=None):
    """Mark queued/running tasks cancelled and best-effort kill YARN apps."""
    with LOCK:
        if task_id:
            targets=[task_id]
        else:
            targets=[s['task_id'] for s in tasks() if s['state'] in ('queued','running')]
        cancelled=[]
        for tid in targets:
            try: s=status(tid)
            except (ValueError,FileNotFoundError): continue
            if s['state'] not in ('queued','running','cancelled'): continue
            CANCELLED.add(tid)
            update(run_path(tid),state='cancelled',stage='已暂停',error='用户已暂停任务。可重新发起；原日志保留。')
            cancelled.append(tid)
    killed=[]
    for tid in cancelled:
        log=run_path(tid)/'hadoop.log'
        if not log.exists(): continue
        apps=list(dict.fromkeys(re.findall(r'application_\d+_\d+',log.read_text(encoding='utf-8',errors='replace'))))
        for app in apps:
            try:
                subprocess.run(['yarn','application','-kill',app],capture_output=True,timeout=30,check=False)
                killed.append(app)
            except Exception: pass
    return {'cancelled':cancelled,'killed_applications':killed}

class CancelledError(RuntimeError):
    pass

def launch(request='default',background=True):
    with LOCK:
        active=[s for s in tasks() if s['state'] in ('queued','running')]
        if active: return active[0]
        task_id=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex[:8]
        folder=run_path(task_id); folder.mkdir()
        CANCELLED.discard(task_id)
        update(folder,task_id=task_id,state='queued',stage='等待 Hadoop',progress=0,request=request,created_at=now())
    if background: threading.Thread(target=execute,args=(task_id,),daemon=True).start()
    else: execute(task_id)
    return status(task_id)

def recover():
    for s in tasks():
        if s['state'] in ('queued','running'):
            update(run_path(s['task_id']),state='failed',error='服务重启中断了任务。请重新发起；原日志保留。')

def execute(task_id):
    folder=run_path(task_id)
    hbase='/lab2/'+task_id
    jobs=[]
    log=open(folder/'hadoop.log','a',encoding='utf-8')
    def ensure_running():
        if task_id in CANCELLED: raise CancelledError('用户已暂停任务')
    def command(args,output=None,timeout=1800):
        ensure_running()
        log.write('\nCOMMAND '+json.dumps(args)+'\n'); log.flush()
        proc=subprocess.Popen(args,stdout=output if output else log,stderr=log)
        deadline=datetime.datetime.now(datetime.timezone.utc).timestamp()+timeout
        while proc.poll() is None:
            if task_id in CANCELLED:
                proc.terminate()
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired: proc.kill()
                raise CancelledError('用户已暂停任务')
            if datetime.datetime.now(datetime.timezone.utc).timestamp()>deadline:
                proc.kill(); raise subprocess.TimeoutExpired(args,timeout)
            threading.Event().wait(0.5)
        if proc.returncode: raise subprocess.CalledProcessError(proc.returncode,args)
    def job(name,inputs,mode,refs=None):
        ensure_running()
        stage={'before-dims':('清洗前：检查用户与电影',15),'before-ratings':('清洗前：检查评分与关联、执行清洗',30),
               'before-score':('汇总清洗前五维评分',45),'after-dims':('清洗后：复查用户与电影',55),
               'after-ratings':('清洗后：复查评分与关联',70),'after-score':('汇总清洗后五维评分',85)}[name]
        update(folder,state='running',stage=stage[0],progress=stage[1])
        files=[folder/'source'/'worker.py',folder/'source'/'quality.py',folder/'rules.json']
        if refs: files.append(refs)
        args=['hadoop','jar',streaming,'-D','mapreduce.job.name=lab2-'+task_id+'-'+name,
              '-D','mapreduce.job.reduces=1','-D','mapreduce.input.fileinputformat.split.maxsize=67108864',
              '-files',','.join(str(p) for p in files)]
        for inp in inputs: args+=['-input',inp]
        dest=hbase+'/'+name
        args+=['-output',dest,'-mapper','python3 worker.py '+mode+'-map',
               '-reducer','python3 worker.py '+mode+'-reduce']
        command(args)
        output=folder/(name+'.jsonl')
        with open(output,'wb') as out: command(['hdfs','dfs','-cat',dest+'/part-*'],out)
        jobs.append({'name':name,'output':dest,'success':True})
        dump(folder/'jobs.json',jobs)
        return output,dest
    def extract(outputs,directory,events):
        directory.mkdir(exist_ok=True)
        handles={t:open(directory/(t+'.dat'),'w',encoding='utf-8',newline='\n') for t in ('users','movies','ratings')}
        refs={'users':[],'movies':[]}
        examples=[]; example_groups={}
        try:
            with open(events,'w',encoding='utf-8') as ef:
                for output in outputs:
                    with open(output,encoding='utf-8') as src:
                        for line in src:
                            key,value=line.split('\t',1)
                            kind,table=key.split('|',1)
                            if kind=='CLEAN':
                                record=json.loads(value)
                                handles[table].write(record+'\n')
                                if table in refs: refs[table].append(record.split('::')[0])
                            elif kind=='EVENT':
                                event=dict(table=table,**json.loads(value))
                                ef.write(json.dumps(event,ensure_ascii=False)+'\n')
                                group=(table,event['action'],tuple(event['reasons']))
                                seen=example_groups.get(group,0)
                                if seen<2 and len(examples)<30: examples.append(event)
                                example_groups[group]=seen+1
        finally:
            for f in handles.values(): f.close()
        return refs,examples
    try:
        ensure_running()
        update(folder,state='running',stage='核验数据与登记版本',progress=5)
        home=os.environ.get('HADOOP_HOME','/opt/hadoop')
        streaming=glob.glob(home+'/share/hadoop/tools/lib/hadoop-streaming-*.jar')[0]
        source=folder/'source'; source.mkdir()
        for name in ('worker.py','quality.py'): shutil.copyfile(ROOT/'hadoop'/name,source/name)
        shutil.copyfile(ROOT/'config'/'rules.json',folder/'rules.json')
        rules=json.loads((folder/'rules.json').read_text(encoding='utf-8'))
        raw_dir=folder/'input'; raw_dir.mkdir()
        hashes={}
        for table in ('users','movies','ratings'):
            original=Path('/data/raw')/(table+'.dat')
            data=original.read_bytes()
            hashes[table]=hashlib.sha256(data).hexdigest()
            # Lossless transcoding only. No row is filtered or repaired here.
            (raw_dir/(table+'.dat')).write_text(data.decode('iso-8859-1'),encoding='utf-8',newline='')
        version='ml1m-'+hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()[:16]
        manifest=dict(task_id=task_id,raw_version=version,source_sha256=hashes,
          rules_version=rules['version'],rules_sha256=hashlib.sha256((folder/'rules.json').read_bytes()).hexdigest(),
          score_version=rules['score_version'],T1=rules['T1'],T2=rules['T2'],split_policy=rules['split_policy'],
          source='Teacher-provided MovieLens 1M anomaly dataset (confirmed by user); derived from GroupLens',input_encoding='ISO-8859-1',output_encoding='UTF-8',
          code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()},created_at=now())
        dump(folder/'manifest.json',manifest)
        command(['hdfs','dfs','-mkdir','-p',hbase+'/raw'])
        for p in raw_dir.iterdir(): command(['hdfs','dfs','-put',str(p),hbase+'/raw/'+p.name])
        dims,dh=job('before-dims',[hbase+'/raw/users.dat',hbase+'/raw/movies.dat'],'audit')
        refs,_=extract([dims],folder/'dimensions',folder/'dimension-events.jsonl')
        refs_path=folder/'refs.json'; dump(refs_path,refs)
        ratings,rh=job('before-ratings',[hbase+'/raw/ratings.dat'],'audit',refs_path)
        before,bh=job('before-score',[dh,rh],'score')
        _,examples=extract([dims,ratings],folder/'clean',folder/'events.jsonl')
        command(['hdfs','dfs','-mkdir','-p',hbase+'/clean'])
        for p in (folder/'clean').iterdir(): command(['hdfs','dfs','-put',str(p),hbase+'/clean/'+p.name])
        adims,adh=job('after-dims',[hbase+'/clean/users.dat',hbase+'/clean/movies.dat'],'audit')
        arefs,_=extract([adims],folder/'after-dimensions',folder/'after-dimension-events.jsonl')
        dump(refs_path,arefs)
        aratings,arh=job('after-ratings',[hbase+'/clean/ratings.dat'],'audit',refs_path)
        after,ah=job('after-score',[adh,arh],'score')
        read_report=lambda p:json.loads(p.read_text(encoding='utf-8').split('\t',1)[1])
        pre,post=read_report(before),read_report(after)
        # Scores above are Hadoop reducer outputs. Host only formats their comparison.
        for table in ('users','movies','ratings'):
            s=pre['tables'].get(table,{})
            if s.get('records',0)!=s.get('kept',0)+s.get('quarantined',0)+s.get('deduplicated',0):
                raise RuntimeError('Accounting invariant failed: '+table)
        clean_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (folder/'clean').iterdir()}
        manifest.update(clean_sha256=clean_hashes,clean_version='clean-'+hashlib.sha256(json.dumps(clean_hashes,sort_keys=True).encode()).hexdigest()[:16],
                        hdfs_clean=hbase+'/clean',completed_at=now())
        dump(folder/'manifest.json',manifest)
        limits=['Accurate 是规则合法性代理分，未核验真实评分或人口属性。',
                'Up-to-date 以 2003-02-28 为历史参照；不代表适用于今天，也不删除合法旧评分。',
                '三表指标按记录数加权，评分表占主导；报告保留各表计数。',
                '隔离与去重可能提高分数，但会损失记录；必须同时检查保留率。',
                '邮编格式与标题年份仅警告并保留，不推断未知事实。',
                'T1/T2 采用预先登记日历边界；后续特征只能使用对应训练期行为。',
                '单机伪分布式验证功能，不能据此推断多机扩展性能。',
                '输入为教师提供的异常数据版本，规模不同于官方原版；文件摘要标识本次实际输入。',
                '维表冲突整组隔离会连带隔离相关评分；这是保守选择，不代表所有隔离记录都真实错误。',
                '按声明编码解码不代表能发现或修复所有历史乱码；不对不确定文本进行猜测替换。']
        report=dict(task_id=task_id,before=pre,after=post,manifest=manifest,jobs=jobs,examples=examples,limitations=limits,
          changes={k:None if pre['scores'][k] is None or post['scores'][k] is None else round(post['scores'][k]-pre['scores'][k],6) for k in pre['scores']})
        report['samples']={}
        for table in ('users','movies','ratings'):
            with open(folder/'clean'/(table+'.dat'),encoding='utf-8') as f:
                report['samples'][table]=[line.strip() for _,line in zip(range(5),f)]
        dump(folder/'report.json',report)
        lines=['# MovieLens 1M 数据治理评估报告','', '任务：'+task_id,'', '## 五维评分','',
               '|维度|清洗前|清洗后|变化|','|---|---:|---:|---:|']
        for k,v in pre['scores'].items(): lines.append('|{}|{}|{}|{}|'.format(k,v,post['scores'][k],report['changes'][k]))
        lines+=['','## 计数与处置','','```json',json.dumps({'before':pre['tables'],'after':post['tables']},ensure_ascii=False,indent=2),'```',
                '','## 评分公式','','```json',json.dumps(pre['definitions'],ensure_ascii=False,indent=2),'```',
                '','## 数据与时间版本','','```json',json.dumps(manifest,ensure_ascii=False,indent=2),'```','', '## 局限','']+['- '+x for x in limits]
        (folder/'report.md').write_text('\n'.join(lines),encoding='utf-8')
        registry=ROOT/'runtime'/'registry'; registry.mkdir(exist_ok=True)
        dump(registry/(task_id+'.json'),manifest)
        text= (folder/'hadoop.log').read_text(encoding='utf-8',errors='replace')
        applications=list(dict.fromkeys(re.findall(r'application_\d+_\d+',text)))
        dump(folder/'execution.json',{'engine':'Hadoop Streaming on YARN','application_ids':applications,'jobs':jobs})
        update(folder,state='completed',stage='完成',progress=100,raw_version=version,clean_version=manifest['clean_version'],application_ids=applications)
    except CancelledError as error:
        update(folder,state='cancelled',stage='已暂停',error=str(error))
    except Exception as error:
        if task_id in CANCELLED:
            update(folder,state='cancelled',stage='已暂停',error='用户已暂停任务。可重新发起；原日志保留。')
        else:
            update(folder,state='failed',error=str(error),stage='执行失败；请查看 Hadoop 日志')
    finally:
        CANCELLED.discard(task_id)
        log.close()

if __name__=='__main__':
    print(json.dumps(launch('CLI integration run',background=False),ensure_ascii=False))
