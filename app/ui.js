const $=id=>document.getElementById(id);
let current='',session=localStorage.getItem('ml1m-session')||'',rendered='',busy=false,completionAsked=new Set();
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const names={Accurate:'准确性',Complete:'完整性',Unique:'唯一性','Up-to-date':'时效性',Consistent:'一致性'};
const labels={users:'用户表',movies:'电影表',ratings:'评分表'};
const fmt=n=>n==null?'无法评价':Number(n).toLocaleString('zh-CN',{maximumFractionDigits:4});
async function api(url,body){const r=await fetch(url,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{});const data=await r.json();if(!r.ok)throw Error(data.error||r.status);return data}
function bubble(text,role='assistant'){const e=document.createElement('div');e.className='bubble '+role;e.textContent=text;$('chat').append(e);$('chat').scrollTop=$('chat').scrollHeight}
function clearResult(){rendered='';$('scores').innerHTML='<p class="empty">此任务尚未完成，暂无最终得分。</p>';$('counts').textContent='暂无结果';$('events').textContent='';$('basis').textContent='结果尚未生成。';$('versions').textContent='暂无版本';$('samples').textContent='暂无样例';$('downloads').innerHTML=''}
function render(r){
 $('scores').innerHTML=Object.keys(names).map(k=>`<div class="score"><h3>${names[k]}</h3><small>${k}</small><strong>${fmt(r.after.scores[k])}</strong><div class="before">清洗前 ${fmt(r.before.scores[k])}</div><div class="delta">变化 ${r.changes[k]>0?'+':''}${fmt(r.changes[k])}</div></div>`).join('');
 $('counts').innerHTML='<table><thead><tr><th>数据表</th><th>原始</th><th>保留</th><th>修复*</th><th>去重</th><th>隔离</th></tr></thead><tbody>'+Object.keys(labels).map(t=>{const s=r.before.tables[t]||{};return `<tr><td>${labels[t]}</td>${['records','kept','repaired','deduplicated','quarantined'].map(k=>`<td>${fmt(s[k]||0)}</td>`).join('')}</tr>`}).join('')+'</tbody></table><p class="fine">* 修复是保留记录的子集。原始数量 = 保留 + 去重 + 隔离。警告记录可能原样保留。</p>';
 $('events').innerHTML=r.examples.length?r.examples.map(e=>`<pre>${esc(JSON.stringify(e,null,2))}</pre>`).join(''):'<p class="empty">没有需要记录的修复、去重、隔离或警告。</p>';
 $('basis').innerHTML='<ul>'+r.limitations.map(x=>'<li>'+esc(x)+'</li>').join('')+'</ul><pre>'+esc(JSON.stringify(r.before.definitions,null,2))+'</pre>';
 $('versions').textContent=JSON.stringify(r.manifest,null,2);$('samples').textContent=JSON.stringify(r.samples,null,2);
 const downloads={'report.md':'评估报告','report.json':'完整结果 JSON','manifest.json':'版本登记','events.jsonl':'异常记录','hadoop.log':'Hadoop 日志','execution.json':'执行证据','clean/users.dat':'清洗后用户','clean/movies.dat':'清洗后电影','clean/ratings.dat':'清洗后评分'};
 $('downloads').innerHTML=Object.entries(downloads).map(([f,n])=>`<a href="/api/download?id=${encodeURIComponent(r.task_id)}&file=${encodeURIComponent(f)}">${n} ↓</a>`).join('');
}
async function refresh(){
 try{
  const all=await api('/api/tasks');
  if(!current&&all.length)current=all[0].task_id;
  $('task-select').innerHTML=all.length?all.map(s=>`<option value="${esc(s.task_id)}" ${s.task_id===current?'selected':''}>${esc(s.task_id)} · ${esc(s.state)}</option>`).join(''):'<option>暂无任务</option>';
  if(!current)return;
  const selected=current;
  const s=all.find(x=>x.task_id===selected)||await api('/api/task?id='+selected);
  if(current!==selected)return;
  $('task-state').textContent=s.stage;$('progress').value=s.progress;
  $('task-meta').textContent=`${s.task_id} · ${s.state} · 更新于 ${new Date(s.updated_at).toLocaleString()}`;
  $('task-error').hidden=s.state!=='failed';$('task-error').textContent=s.error||'';
  if(s.state==='failed')$('task-error').innerHTML=esc(s.error||'')+` <a href="/api/download?id=${s.task_id}&file=hadoop.log">下载诊断日志</a>`;
  if(s.state==='completed'&&rendered!==selected){
   const report=await api('/api/report?id='+selected);
   if(current!==selected)return;
   render(report);rendered=selected;
  }
  if(s.state==='completed'&&completionAsked.has(selected)&&!busy){
   completionAsked.delete(selected);
   await send('请读取刚完成的当前任务报告，解释五维变化、数据处置和评价局限。',true);
  }
 }catch(e){$('task-error').hidden=false;$('task-error').textContent='连接暂时失败：'+e.message}
}
async function send(text,automatic=false){if(busy)return;busy=true;$('send').disabled=true;bubble(automatic?'任务已完成，正在请 Agent 解读报告…':text,automatic?'assistant':'user');try{const r=await api('/api/chat',{message:text,session_id:session||undefined,task_id:current||undefined});session=r.session_id;localStorage.setItem('ml1m-session',session);bubble(r.reply);if(r.tools.length)bubble('实际调用工具：'+r.tools.join(' → '));if(r.task_id&&r.task_id!==current){current=r.task_id;clearResult()}if(r.tools.includes('start_pipeline'))completionAsked.add(r.task_id)}catch(e){bubble(e.message,'error')}finally{busy=false;$('send').disabled=false;await refresh()}}
$('chat-form').addEventListener('submit',e=>{e.preventDefault();const text=$('prompt').value.trim();if(text){$('prompt').value='';send(text)}});
document.querySelectorAll('[data-prompt]').forEach(b=>b.onclick=()=>{$('prompt').value=b.dataset.prompt;$('prompt').focus()});
$('reset').onclick=()=>{session='';localStorage.removeItem('ml1m-session');$('chat').innerHTML='';bubble('已开始新对话。当前选中的任务仍可继续查询。')};
$('task-select').onchange=e=>{current=e.target.value;clearResult();refresh()};
async function health(){try{const h=await api('/api/health');$('health').textContent='服务在线';$('model-note').textContent=h.model_configured?'模型已配置：'+h.model+'（实际连接以请求结果为准）':'模型尚未配置：请在 lab2/.env 填写服务地址、模型名和密钥。';$('model-note').className='notice'+(h.model_configured?' ready':'')}catch(e){$('health').textContent='服务离线'}}
health();refresh();setInterval(refresh,4000);setInterval(health,30000);
