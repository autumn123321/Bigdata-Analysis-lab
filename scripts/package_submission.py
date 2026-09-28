"""Package source and verified results; never include .env or chat histories."""
import json
from pathlib import Path
import sys
import zipfile

root=Path(__file__).resolve().parents[1]
task=sys.argv[1]
if '/' in task or '\\' in task or '..' in task: raise ValueError('Invalid task ID')
run=root/'runtime/runs'/task
if json.loads((run/'status.json').read_text(encoding='utf-8'))['state']!='completed':
    raise RuntimeError('Only completed runs can be packaged')
if not json.loads((run/'verification.json').read_text(encoding='utf-8'))['passed']:
    raise RuntimeError('Run independent verification first')
output=root/'deliverables';output.mkdir(exist_ok=True)
target=output/('lab2-iteration1-'+task+'.zip')
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
    for name in ('README.md','完整演示操作指南.md','Dockerfile','compose.yaml','.env.example','.dockerignore','.gitignore'):
        z.write(root/name,name)
    for directory in ('app','hadoop','config','scripts','tests','docs'):
        for p in (root/directory).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts: z.write(p,p.relative_to(root))
    for name in ('report.md','report.json','manifest.json','rules.json','execution.json','jobs.json','hadoop.log','verification.json'):
        z.write(run/name,'results/'+task+'/'+name)
    for p in (run/'source').glob('*.py'): z.write(p,'results/'+task+'/source/'+p.name)
    for name in ('live-agent-verification.json','agent-start-verification.json','http-verification.json','download-verification.json','acceptance.json'):
        p=root/'runtime'/name
        if p.exists(): z.write(p,'results/'+name)
print(target)
print('Source and evidence packaged. Raw data, cleaned dataset, .env and sessions excluded; clean data remains in runtime/runs/'+task+'/clean/.')
