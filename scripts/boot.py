"""Start a persistent single-node HDFS/YARN cluster without SSH."""
import os
import pathlib
import subprocess
import time
import urllib.request
from xml.sax.saxutils import escape

home = pathlib.Path(os.environ.get('HADOOP_HOME', '/opt/hadoop'))
conf = home / 'etc/hadoop'
os.environ.update(HADOOP_HOME=str(home), HADOOP_CONF_DIR=str(conf),
                 HADOOP_LOG_DIR='/hadoop-data/logs', HADOOP_HEAPSIZE='256',
                 HDFS_NAMENODE_USER='root', HDFS_DATANODE_USER='root',
                 YARN_RESOURCEMANAGER_USER='root', YARN_NODEMANAGER_USER='root')
os.environ['PATH'] = str(home / 'bin') + ':' + os.environ['PATH']
configs = {
 'core-site.xml': {'fs.defaultFS':'hdfs://lab:9000', 'hadoop.tmp.dir':'/hadoop-data/tmp'},
 'hdfs-site.xml': {'dfs.replication':1, 'dfs.namenode.name.dir':'file:///hadoop-data/name',
  'dfs.datanode.data.dir':'file:///hadoop-data/data', 'dfs.permissions.enabled':'false',
  'dfs.namenode.http-address':'0.0.0.0:9870'},
 'mapred-site.xml': {'mapreduce.framework.name':'yarn', 'mapreduce.application.classpath':
  str(home)+'/share/hadoop/mapreduce/*,'+str(home)+'/share/hadoop/mapreduce/lib/*',
  'mapreduce.map.memory.mb':512, 'mapreduce.reduce.memory.mb':512,
  'mapreduce.map.java.opts':'-Xmx256m', 'mapreduce.reduce.java.opts':'-Xmx256m',
  'yarn.app.mapreduce.am.resource.mb':512, 'yarn.app.mapreduce.am.command-opts':'-Xmx256m',
  'mapreduce.map.env':'HADOOP_MAPRED_HOME='+str(home),
  'mapreduce.reduce.env':'HADOOP_MAPRED_HOME='+str(home),
  'yarn.app.mapreduce.am.env':'HADOOP_MAPRED_HOME='+str(home)},
 'yarn-site.xml': {'yarn.resourcemanager.hostname':'lab',
  'yarn.nodemanager.aux-services':'mapreduce_shuffle',
  'yarn.nodemanager.resource.memory-mb':3072, 'yarn.nodemanager.resource.cpu-vcores':4,
  'yarn.scheduler.minimum-allocation-mb':256, 'yarn.scheduler.maximum-allocation-mb':3072,
  'yarn.nodemanager.pmem-check-enabled':'false', 'yarn.nodemanager.vmem-check-enabled':'false',
  'yarn.nodemanager.disk-health-checker.max-disk-utilization-per-disk-percentage':99,
  'yarn.nodemanager.env-whitelist':'JAVA_HOME,HADOOP_COMMON_HOME,HADOOP_HDFS_HOME,HADOOP_CONF_DIR,HADOOP_YARN_HOME,HADOOP_MAPRED_HOME,PATH,LANG,TZ',
  'yarn.nodemanager.local-dirs':'/hadoop-data/yarn/local', 'yarn.nodemanager.log-dirs':'/hadoop-data/yarn/log'}
}
for filename, props in configs.items():
 (conf / filename).write_text('<configuration>' + ''.join(
  '<property><name>'+k+'</name><value>'+escape(str(v))+'</value></property>'
  for k,v in props.items()) + '</configuration>', encoding='utf-8')
pathlib.Path('/hadoop-data/logs').mkdir(parents=True, exist_ok=True)
if not pathlib.Path('/hadoop-data/name/current/VERSION').exists():
 subprocess.run(['hdfs','namenode','-format','-nonInteractive'], check=True)
for command in [['hdfs','--daemon','start','namenode'], ['hdfs','--daemon','start','datanode'],
                ['yarn','--daemon','start','resourcemanager'], ['yarn','--daemon','start','nodemanager']]:
 subprocess.run(command, check=True)
for attempt in range(90):
 try:
  with urllib.request.urlopen('http://lab:8088/ws/v1/cluster/nodes', timeout=2) as r:
   if b'RUNNING' in r.read(): break
 except Exception: pass
 time.sleep(2)
else:
 raise RuntimeError('YARN NodeManager did not become ready; inspect /hadoop-data/logs')
subprocess.run(['hdfs','dfsadmin','-safemode','wait'], check=True)
os.execvp('python3', ['python3','/workspace/app/server.py'])
