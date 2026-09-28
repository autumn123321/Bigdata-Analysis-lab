"""Independent read-only invariants for a completed real Hadoop run."""
import collections
import hashlib
import json
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[1]
task=sys.argv[1]
if '/' in task or '\\' in task or '..' in task: raise ValueError('Invalid task ID')
folder=root/'runtime/runs'/task
report=json.loads((folder/'report.json').read_text(encoding='utf-8'))
manifest=report['manifest']
evidence={'task_id':task,'checks':[]}
ids={};actual={}
for table in ('users','movies'):
    records=[line.rstrip('\n').split('::') for line in (folder/'clean'/(table+'.dat')).open(encoding='utf-8')]
    ids[table]={r[0] for r in records}
    assert len(ids[table])==len(records),'Duplicate entity identity'
    actual[table]=len(records)
keys=set();splits=collections.Counter();count=0;recent=0
rules=json.loads((folder/'rules.json').read_text(encoding='utf-8'))
for line in (folder/'clean/ratings.dat').open(encoding='utf-8'):
    user,movie,rating,timestamp=line.rstrip('\n').split('::')
    assert user in ids['users'] and movie in ids['movies'],'Orphan rating'
    assert rating in ('1','2','3','4','5'),'Invalid rating'
    t=int(timestamp)
    assert rules['timestamp_min']<=t<=rules['timestamp_max'],'Invalid timestamp'
    key=(user,movie,t)
    assert key not in keys,'Duplicate rating event'
    keys.add(key);count+=1
    splits['train' if t<=manifest['T1'] else 'validation' if t<=manifest['T2'] else 'test']+=1
    recent+=int(rules['reference_time']-rules['freshness_days']*86400<=t<=rules['reference_time'])
actual['ratings']=count
for table,n in actual.items():
    before=report['before']['tables'][table];after=report['after']['tables'][table]
    assert n==before.get('kept',0)==after['records']
    assert before['records']==n+before.get('quarantined',0)+before.get('deduplicated',0)
    original=root/'ml-1m/ml-1m'/(table+'.dat')
    assert hashlib.sha256(original.read_bytes()).hexdigest()==manifest['source_sha256'][table],'Original changed'
    assert hashlib.sha256((folder/'clean'/(table+'.dat')).read_bytes()).hexdigest()==manifest['clean_sha256'][table+'.dat']
for split,n in splits.items(): assert n==report['after']['tables']['ratings'][split]
assert round(100*recent/count,6)==report['after']['scores']['Up-to-date']
execution=json.loads((folder/'execution.json').read_text())
assert len(execution['jobs'])==6 and len(execution['application_ids'])==6
events=collections.Counter()
with (folder/'events.jsonl').open(encoding='utf-8') as f:
    for line in f:
        e=json.loads(line);events[e['action']]+=e['count']
for action,key in [('quarantine','quarantined'),('deduplicate','deduplicated'),('repair','repaired')]:
    assert events[action]==report['before']['counts'].get(key,0)
evidence.update(passed=True,output_records=actual,splits=dict(splits),events=dict(events),
    checks=['source and output SHA-256','entity and rating identity uniqueness','rating domain and timestamps',
            'cross-table referential integrity','before/after accounting','event log reconciliation',
            'temporal boundary counts','independent freshness count','six actual YARN application IDs'])
(folder/'verification.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(evidence,ensure_ascii=False,indent=2))
