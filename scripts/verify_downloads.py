"""Read localhost downloads and compare their hashes with stored artifacts."""
import hashlib
import json
from pathlib import Path
import sys
import urllib.parse
import urllib.request

root=Path(__file__).resolve().parents[1]
task=sys.argv[1]
if '/' in task or '\\' in task or '..' in task: raise ValueError('Invalid task ID')
files=['report.md','report.json','manifest.json','execution.json','events.jsonl',
       'clean/users.dat','clean/movies.dat','clean/ratings.dat']
verified=[]
for name in files:
    url='http://localhost:8765/api/download?'+urllib.parse.urlencode({'id':task,'file':name})
    digest=hashlib.sha256()
    with urllib.request.urlopen(url,timeout=30) as response:
        assert response.headers['Content-Disposition'].startswith('attachment;')
        while True:
            block=response.read(65536)
            if not block: break
            digest.update(block)
    expected=hashlib.sha256((root/'runtime/runs'/task/name).read_bytes()).hexdigest()
    assert digest.hexdigest()==expected,name
    verified.append(name)
out={'passed':True,'task_id':task,'verified_files':verified}
(root/'runtime/download-verification.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps(out))
