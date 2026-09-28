"""Hadoop Streaming: keyed audit/clean, then distributed metric aggregation."""
import collections
import itertools
import json
import os
import sys
# Hadoop localizes each -files resource as a separate symlink. Python resolves
# the script symlink, so explicitly include the task's working directory.
sys.path.insert(0, os.getcwd())
from quality import examine

def emit(key, value):
    print(key+'\t'+json.dumps(value, ensure_ascii=True, separators=(',',':')))

def audit_map():
    table = os.path.basename(os.environ.get('mapreduce_map_input_file', os.environ.get('map_input_file',''))).split('.')[0]
    if table not in ('users','movies','ratings'): raise ValueError('Unknown input table '+table)
    for line in sys.stdin:
        raw = line.rstrip('\r\n')
        result = examine(table, raw, RULES)
        emit(table+'|'+result['key'], raw)

def audit_reduce():
    refs = json.load(open('refs.json')) if os.path.exists('refs.json') else None
    if refs is not None: refs = {table:set(ids) for table,ids in refs.items()}
    stats = collections.defaultdict(collections.Counter)
    def rows():
        for line in sys.stdin:
            key, value = line.rstrip('\n').split('\t',1)
            yield key, json.loads(value)
    for key, group in itertools.groupby(rows(), lambda x:x[0]):
        table = key.split('|',1)[0]
        # Groups are business identities, not whole datasets.
        variants = collections.Counter(raw for _,raw in group)
        examined = [(raw,count,examine(table,raw,RULES,refs if table=='ratings' else None)) for raw,count in variants.items()]
        # Prefer an already canonical representative, independent of shuffle order.
        examined.sort(key=lambda item:(item[2]['changed'],item[0]))
        canonicals = {'::'.join(r['fields']) for _,_,r in examined}
        conflict = len(canonicals)>1
        s = stats[table]
        n = sum(variants.values())
        s['records'] += n
        s['unique'] += 1
        s['duplicate_excess'] += n-1
        s['conflict_records'] += n if conflict else 0
        accepted = False
        for raw,count,r in examined:
            s['complete'] += count*int(r['complete'])
            domain_errors = [e for e in r['errors'] if not e.endswith('_reference_unavailable')]
            s['accurate_proxy'] += count*int(not domain_errors)
            s['consistent'] += count*int(r['valid'] and not conflict and not r['changed'])
            t = r['timestamp']
            if table=='ratings':
                recent = t is not None and RULES['reference_time']-RULES['freshness_days']*86400 <= t <= RULES['reference_time']
                s['recent'] += count*int(recent)
                s['temporal_valid'] += count*int(t is not None and RULES['timestamp_min']<=t<=RULES['timestamp_max'])
            if conflict or not r['valid']:
                reasons = (['conflicting_business_key'] if conflict else [])+r['errors']
                s['quarantined'] += count
                emit('EVENT|'+table, dict(action='quarantine', count=count, raw=raw, reasons=reasons))
                continue
            if not accepted:
                clean = '::'.join(r['fields'])
                emit('CLEAN|'+table, clean)
                s['kept'] += 1
                if table=='ratings':
                    split = 'train' if t<=RULES['T1'] else ('validation' if t<=RULES['T2'] else 'test')
                    s[split] += 1
                if r['changed']:
                    s['repaired'] += 1
                    emit('EVENT|'+table, dict(action='repair',count=1,raw=raw,clean=clean,reasons=['safe_normalization']))
                if r['warnings']:
                    s['warning_records'] += 1
                    emit('EVENT|'+table, dict(action='retain_warning',count=1,raw=raw,reasons=r['warnings']))
                duplicates = count-1
                accepted = True
            else:
                duplicates = count
            if duplicates:
                s['deduplicated'] += duplicates
                emit('EVENT|'+table,dict(action='deduplicate',count=duplicates,raw=raw,reasons=['same_normalized_business_record']))
    for table,stat in stats.items(): emit('METRIC|'+table, dict(stat))

def score_map():
    for line in sys.stdin:
        if line.startswith('METRIC|'): print(line.rstrip('\n'))

def score_reduce():
    tables = collections.defaultdict(collections.Counter)
    for line in sys.stdin:
        key,value=line.split('\t',1)
        tables[key.split('|')[1]].update(json.loads(value))
    total=collections.Counter()
    for s in tables.values(): total.update(s)
    def ratio(a,b): return round(100*a/b,6) if b else None
    score={k:ratio(total[n],total['records']) for k,n in
           [('Accurate','accurate_proxy'),('Complete','complete'),('Unique','unique'),('Consistent','consistent')]}
    score['Up-to-date']=ratio(tables['ratings']['recent'],tables['ratings']['records'])
    emit('REPORT',dict(scores=score, counts=dict(total), tables={k:dict(v) for k,v in tables.items()},
         definitions={'Accurate':'100 × domain-valid records / all records (proxy; truth unverified)',
          'Complete':'100 × records with expected field count and all mandatory fields / all records',
          'Unique':'100 × distinct normalized business keys / all records',
          'Consistent':'100 × valid, canonical, nonconflicting and reference-consistent records / all records',
          'Up-to-date':'100 × ratings within 365 days before 2003-02-28T23:59:59Z / all ratings'},
         score_version=RULES['score_version']))

if __name__=='__main__':
    RULES=json.load(open('rules.json',encoding='utf-8'))
    {'audit-map':audit_map,'audit-reduce':audit_reduce,'score-map':score_map,'score-reduce':score_reduce}[sys.argv[1]]()
