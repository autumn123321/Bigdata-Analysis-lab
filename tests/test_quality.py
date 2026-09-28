"""Synthetic fixtures only: never mixed into the supplied MovieLens dataset."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'hadoop'))
from quality import examine
RULES=json.loads((ROOT/'config/rules.json').read_text())

class QualityTests(unittest.TestCase):
    def test_postal_zero_and_non_us_code_retained(self):
        r=examine('users','1::F::18::4::00123',RULES)
        self.assertEqual(r['fields'][4],'00123'); self.assertTrue(r['valid'])
        r=examine('users','2::M::25::0::SW1A',RULES)
        self.assertTrue(r['valid']); self.assertIn('zip_format_unverified_retained',r['warnings'])

    def test_illegal_rating_and_missing_fields(self):
        for line in ('1::1::6::978300000','1::1::4.5::978300000','1::1::::978300000','1::1::5'):
            self.assertFalse(examine('ratings',line,RULES)['valid'])

    def test_old_valid_event_retained_and_different_times_distinct(self):
        a=examine('ratings','1::1::4::956703932',RULES)
        b=examine('ratings','1::1::4::978300000',RULES)
        self.assertTrue(a['valid']); self.assertNotEqual(a['key'],b['key'])

    def test_orphan_reference(self):
        r=examine('ratings','1::2::4::978300000',RULES,{'users':['1'],'movies':['1']})
        self.assertIn('movie_reference_unavailable',r['errors'])

    def test_hadoop_worker_accounting_conflicts_and_repairs(self):
        fixtures={'users':['1::F::18::4::00123','1::F::18::4::00123',
                           '2::M::25::0::12345','2::F::25::0::12345',' 3 ::m::25::0::90210']}
        result=self.workers(fixtures)
        stat=next(v for k,v in result if k=='METRIC|users')
        self.assertEqual(stat['records'],5)
        self.assertEqual(stat['kept'],2)
        self.assertEqual(stat['deduplicated'],1)
        self.assertEqual(stat['quarantined'],2)
        self.assertEqual(stat['repaired'],1)
        kept=[v for k,v in result if k=='CLEAN|users']
        self.assertIn('3::M::25::0::90210',kept)
        self.assertFalse(any(v.startswith('2::') for v in kept))

    def test_timestamp_units_and_temporal_splits(self):
        self.assertFalse(examine('ratings','1::1::5::978300000000',RULES)['valid'])
        fixtures={'ratings':['1::1::5::978307199','1::1::4::978307200',
                             '1::1::3::993945599','1::1::2::993945600']}
        stats=next(v for k,v in self.workers(fixtures) if k=='METRIC|ratings')
        self.assertEqual((stats['train'],stats['validation'],stats['test']),(1,2,1))

    def workers(self,fixtures):
        temp_root=ROOT/'runtime'/'tests';temp_root.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as temp:
            d=Path(temp)
            for file in ('worker.py','quality.py'): shutil.copyfile(ROOT/'hadoop'/file,d/file)
            shutil.copyfile(ROOT/'config/rules.json',d/'rules.json')
            (d/'refs.json').write_text(json.dumps({'users':['1'],'movies':['1']}))
            mapped=[]
            for table,lines in fixtures.items():
                env=dict(os.environ,mapreduce_map_input_file='/fixture/'+table+'.dat',PYTHONIOENCODING='utf-8')
                r=subprocess.run([sys.executable,'worker.py','audit-map'],input='\n'.join(lines)+'\n',
                                 text=True,capture_output=True,encoding='utf-8',cwd=d,env=env,check=True)
                mapped.extend(r.stdout.splitlines())
            r=subprocess.run([sys.executable,'worker.py','audit-reduce'],input='\n'.join(sorted(mapped))+'\n',
                             text=True,capture_output=True,encoding='utf-8',cwd=d,check=True)
            return [(line.split('\t',1)[0],json.loads(line.split('\t',1)[1])) for line in r.stdout.splitlines()]

if __name__=='__main__': unittest.main(verbosity=2)
