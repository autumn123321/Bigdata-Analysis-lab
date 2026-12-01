"""Protocol unit tests; mock responses are not experiment results."""
import json
from pathlib import Path
import sys
import unittest
import urllib.error
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
import agent

class Response:
    def __init__(self,message): self.data=json.dumps({'choices':[{'message':message}]}).encode()
    def __enter__(self): return self
    def __exit__(self,*args): pass
    def read(self): return self.data

class AgentTests(unittest.TestCase):
    def test_missing_config_fails_without_starting_pipeline(self):
        with patch.object(agent,'settings',return_value={'LLM_BASE_URL':'','LLM_MODEL':'','LLM_API_KEY':''}),patch.object(agent.pipeline,'launch') as launch:
            with self.assertRaisesRegex(RuntimeError,'模型尚未配置'): agent.chat([],'开始清洗')
            launch.assert_not_called()

    def test_tool_result_returned_to_model_and_recorded(self):
        cfg={'LLM_BASE_URL':'https://example.invalid/v1','LLM_MODEL':'test','LLM_API_KEY':'test-only'}
        first=Response({'role':'assistant','content':None,'tool_calls':[{'id':'call-1','type':'function',
                         'function':{'name':'get_rules','arguments':'{}'}}]})
        second=Response({'role':'assistant','content':'Test protocol response'})
        with patch.object(agent,'settings',return_value=cfg),patch.object(agent.urllib.request,'urlopen',side_effect=[first,second]) as api:
            result=agent.chat([],'读取默认规则')
            sent=json.loads(api.call_args_list[1].args[0].data)
            self.assertEqual(sent['messages'][-1]['role'],'tool')
            self.assertEqual(sent['messages'][-1]['tool_call_id'],'call-1')
            self.assertIn('ml1m-conservative-v1',sent['messages'][-1]['content'])
            self.assertEqual(result['trace'][0]['tool'],'get_rules')

    def test_non_thinking_mode_is_sent_on_every_tool_round(self):
        cfg={'LLM_BASE_URL':'https://example.invalid/v1','LLM_MODEL':'test','LLM_API_KEY':'test',
             'LLM_DISABLE_THINKING':'1'}
        first=Response({'role':'assistant','content':None,'tool_calls':[{'id':'call-1','type':'function',
                        'function':{'name':'get_rules','arguments':'{}'}}]})
        second=Response({'role':'assistant','content':'Test response'})
        with patch.object(agent,'settings',return_value=cfg),patch.object(
                agent.urllib.request,'urlopen',side_effect=[first,second]) as api:
            agent.chat([],'读取默认规则')
        payloads=[json.loads(call.args[0].data) for call in api.call_args_list]
        self.assertEqual([p['thinking'] for p in payloads],[{'type':'disabled'},{'type':'disabled'}])

    def test_unregistered_tool_rejected(self):
        cfg={'LLM_BASE_URL':'https://example.invalid/v1','LLM_MODEL':'test','LLM_API_KEY':'test-only'}
        first=Response({'role':'assistant','content':None,'tool_calls':[{'id':'call-1','type':'function',
                         'function':{'name':'shell','arguments':'{}'}}]})
        second=Response({'role':'assistant','content':'Unsupported'})
        with patch.object(agent,'settings',return_value=cfg),patch.object(agent.urllib.request,'urlopen',side_effect=[first,second]),patch.object(agent,'dispatch') as dispatch:
            result=agent.chat([],'测试不支持工具')
            dispatch.assert_not_called()
            self.assertIn('error',result['trace'][0]['result'])

    def test_start_returns_task_without_model_polling(self):
        cfg={'LLM_BASE_URL':'https://example.invalid/v1','LLM_MODEL':'test','LLM_API_KEY':'test-only'}
        first=Response({'role':'assistant','content':None,'tool_calls':[{'id':'call-1','type':'function',
                         'function':{'name':'start_pipeline','arguments':'{}'}}]})
        second=Response({'role':'assistant','content':'Started'})
        with patch.object(agent,'settings',return_value=cfg),patch.object(agent.urllib.request,'urlopen',side_effect=[first,second]) as api,patch.object(agent.pipeline,'launch',return_value={'task_id':'test-task','state':'queued'}):
            result=agent.chat([],'开始清洗')
            self.assertEqual(json.loads(api.call_args_list[1].args[0].data)['tool_choice'],'none')
            self.assertEqual(result['task_id'],'test-task')

    def test_network_failure_after_start_keeps_real_task(self):
        cfg={'LLM_BASE_URL':'https://example.invalid/v1','LLM_MODEL':'test','LLM_API_KEY':'test-only'}
        first=Response({'role':'assistant','content':None,'tool_calls':[{'id':'call-1','type':'function',
                         'function':{'name':'start_pipeline','arguments':'{}'}}]})
        with patch.object(agent,'settings',return_value=cfg),patch.object(agent.urllib.request,'urlopen',side_effect=[first,urllib.error.URLError('test offline')]),patch.object(agent.pipeline,'launch',return_value={'task_id':'test-task','state':'queued'}):
            result=agent.chat([],'开始清洗')
            self.assertEqual(result['task_id'],'test-task')
            self.assertIn('连接失败',result['reply'])
            self.assertEqual(result['trace'][0]['tool'],'start_pipeline')

class AnalysisRegistryTests(unittest.TestCase):
    """Requirement-level checks against the registered analysis artifacts."""
    root=Path(__file__).resolve().parents[1]
    ready=(root/'runtime/analysis/current/report.json').exists()

    @unittest.skipUnless(ready,'analysis artifacts not trained in this workspace')
    def test_user_without_training_history_is_unavailable(self):
        result=agent.analysis.classify_predict(1,1193)
        self.assertEqual(result['state'],'unavailable')
        self.assertIn('无可用评分',result['reason'])
        self.assertNotIn('predictions',result)

    @unittest.skipUnless(ready,'analysis artifacts not trained in this workspace')
    def test_normal_user_still_predicts_with_both_algorithms(self):
        result=agent.analysis.classify_predict(32,1193)
        self.assertEqual(result['state'],'ok')
        self.assertEqual(len(result['predictions']),2)
        self.assertTrue(all('model_version' in p for p in result['predictions']))

    def test_missing_clean_task_returns_explicit_status(self):
        result=agent.analysis.train_all('no-such-task')
        self.assertEqual(result['state'],'unavailable')
        self.assertIn('清洗任务不存在',result['reason'])

    @unittest.skipUnless(ready,'analysis artifacts not trained in this workspace')
    def test_cluster_on_demand_cluster_count(self):
        result=agent.analysis.cluster_lookup(user_id=32,algo='kmeans',n_clusters=2)
        self.assertEqual(result['state'],'ok')
        self.assertTrue(result['on_demand'])
        block=result['algorithms'][0]
        self.assertEqual(block['params']['n_clusters'],2)
        self.assertTrue(block['model_version'].endswith('k2-ondemand'))
        self.assertEqual(block['results'][0]['state'],'ok')

    def test_cluster_rejects_invalid_cluster_count(self):
        result=agent.analysis.cluster_lookup(user_id=32,algo='kmeans',n_clusters=1)
        self.assertEqual(result['state'],'unavailable')

    @unittest.skipUnless(ready,'analysis artifacts not trained in this workspace')
    def test_profile_sample_available_and_missing_user_explained(self):
        ok=agent.analysis.profile_lookup(32)
        self.assertEqual(ok['state'],'ok')
        self.assertEqual(len(ok['dimensions']),24)
        missing=agent.analysis.profile_lookup(1)
        self.assertEqual(missing['state'],'unavailable')
        self.assertIn('不在训练期画像中',missing['reason'])

if __name__=='__main__':unittest.main(verbosity=2)
