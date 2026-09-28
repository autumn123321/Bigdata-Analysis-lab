const $=id=>document.getElementById(id);
let current='',session=localStorage.getItem('ml1m-session')||'',rendered='',busy=false,taskActive=false,completionAsked=new Set(),chatAbort=null;
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const names={Accurate:'准确性',Complete:'完整性',Unique:'唯一性','Up-to-date':'时效性',Consistent:'一致性'};
const labels={users:'用户表',movies:'电影表',ratings:'评分表'};
const fmt=n=>n==null?'无法评价':Number(n).toLocaleString('zh-CN',{maximumFractionDigits:4});
async function api(url,body,signal){
  const r=await fetch(url,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),signal}:{signal});
  const data=await r.json();if(!r.ok)throw Error(data.error||r.status);return data
}
function updatePauseBtn(){$('pause').hidden=!(busy||taskActive)}
function setBusy(on){
  busy=!!on;$('send').disabled=busy;
  if(!busy) chatAbort=null;
  updatePauseBtn();
}
function inline(s){
  return esc(s)
    .replace(/`([^`]+)`/g,'<code>$1</code>')
    .replace(/\*\*([^*]+)\*\*/g,'<strong>$1</strong>')
    .replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g,'$1<em>$2</em>')
    .replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g,'<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
}
function md(src){
  const lines=String(src??'').replace(/\r\n?/g,'\n').split('\n');
  const out=[]; let i=0;
  const flushPara=buf=>{if(!buf.length)return;out.push('<p>'+buf.map(inline).join('<br>')+'</p>');buf.length=0};
  while(i<lines.length){
    const line=lines[i];
    if(!line.trim()){i++;continue}
    if(/^```/.test(line)){
      const code=[];i++;
      while(i<lines.length&&!/^```/.test(lines[i])){code.push(lines[i]);i++}
      if(i<lines.length)i++;
      out.push('<pre><code>'+esc(code.join('\n'))+'</code></pre>');continue;
    }
    if(/^#{1,3} /.test(line)){
      const level=line.match(/^#+/)[0].length;
      out.push(`<h${level+1}>`+inline(line.replace(/^#{1,3} /,''))+'</h'+(level+1)+'>');i++;continue;
    }
    if(/^(-{3,}|\*{3,}|_{3,})\s*$/.test(line)){out.push('<hr>');i++;continue}
    if(/^\|.+\|/.test(line)&&i+1<lines.length&&/^\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?\s*$/.test(lines[i+1])){
      const split=row=>row.replace(/^\||\|$/g,'').split('|').map(c=>c.trim());
      const head=split(line);i+=2;const body=[];
      while(i<lines.length&&/^\|.+\|/.test(lines[i])){body.push(split(lines[i]));i++}
      out.push('<div class="md-table"><table><thead><tr>'+head.map(c=>'<th>'+inline(c)+'</th>').join('')+'</tr></thead><tbody>'+
        body.map(r=>'<tr>'+r.map(c=>'<td>'+inline(c)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>');continue;
    }
    if(/^([-*+] |\d+\. )/.test(line)){
      const ordered=/^\d+\. /.test(line);const tag=ordered?'ol':'ul';const items=[];
      while(i<lines.length&&(ordered?/^\d+\. /.test(lines[i]):/^[-*+] /.test(lines[i]))){
        items.push('<li>'+inline(lines[i].replace(/^([-*+] |\d+\. )/,''))+'</li>');i++;
      }
      out.push('<'+tag+'>'+items.join('')+'</'+tag+'>');continue;
    }
    const para=[];
    while(i<lines.length&&lines[i].trim()&&!/^```/.test(lines[i])&&!/^#{1,3} /.test(lines[i])&&
          !/^(-{3,}|\*{3,}|_{3,})\s*$/.test(lines[i])&&!/^([-*+] |\d+\. )/.test(lines[i])&&
          !(/^\|.+\|/.test(lines[i])&&i+1<lines.length&&/^\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?\s*$/.test(lines[i+1]))){
      para.push(lines[i]);i++;
    }
    flushPara(para);
  }
  return out.join('')||'<p></p>';
}
function bubble(text,role='assistant'){
  const e=document.createElement('div');
  e.className='bubble '+role+(role==='assistant'?' md':'');
  if(role==='assistant') e.innerHTML=md(text);
  else if(role==='user'){
    e.textContent=text; e.title='点击填入输入框，可修改后再次发送'; e.tabIndex=0;
    e.addEventListener('click',()=>{$('prompt').value=text;$('prompt').focus();$('prompt').setSelectionRange(text.length,text.length)});
    e.addEventListener('keydown',ev=>{if(ev.key==='Enter'||ev.key===' '){ev.preventDefault();e.click()}});
  } else e.textContent=text;
  $('chat').append(e);$('chat').scrollTop=$('chat').scrollHeight;
}
const DL_ICON='<svg class="dl-icon" viewBox="0 0 16 16" aria-hidden="true"><path fill="currentColor" d="M8 1a.75.75 0 0 1 .75.75v6.69l2.22-2.22a.75.75 0 1 1 1.06 1.06l-3.5 3.5a.75.75 0 0 1-1.06 0l-3.5-3.5a.75.75 0 0 1 1.06-1.06l2.22 2.22V1.75A.75.75 0 0 1 8 1Zm-5 11.25a.75.75 0 0 0 0 1.5h10a.75.75 0 0 0 0-1.5H3Z"/></svg>';
function clearResult(){rendered='';$('scores').innerHTML='<p class="empty">此任务尚未完成，暂无最终得分。</p>';$('counts').textContent='暂无结果';$('events').textContent='';$('basis').textContent='结果尚未生成。';$('versions').textContent='暂无版本';$('samples').textContent='暂无样例';$('downloads').innerHTML='<p class="empty">任务完成后可在此下载报告与清洗数据。</p>'}
function render(r){
 $('scores').innerHTML=Object.keys(names).map(k=>{
  const d=r.changes[k], up=d>0, down=d<0, cls=up?'up':down?'down':'flat';
  const sign=up?'+':'';
  return `<div class="score"><h3>${names[k]}</h3><small>${k}</small>
    <div class="after-block"><span class="lbl">清洗后</span><strong>${fmt(r.after.scores[k])}</strong></div>
    <div class="meta-row"><span class="before">清洗前 ${fmt(r.before.scores[k])}</span>
    <span class="delta ${cls}">变化 ${sign}${fmt(d)}</span></div></div>`;
 }).join('');
 $('counts').innerHTML='<table><thead><tr><th>数据表</th><th>原始</th><th>保留</th><th>修复*</th><th>去重</th><th>隔离</th></tr></thead><tbody>'+Object.keys(labels).map(t=>{const s=r.before.tables[t]||{};return `<tr><td>${labels[t]}</td>${['records','kept','repaired','deduplicated','quarantined'].map(k=>`<td>${fmt(s[k]||0)}</td>`).join('')}</tr>`}).join('')+'</tbody></table><p class="fine">* 修复是保留记录的子集。原始数量 = 保留 + 去重 + 隔离。警告记录可能原样保留。</p>';
 $('events').innerHTML=r.examples.length?r.examples.map(e=>`<pre>${esc(JSON.stringify(e,null,2))}</pre>`).join(''):'<p class="empty">没有需要记录的修复、去重、隔离或警告。</p>';
 $('basis').innerHTML='<ul>'+r.limitations.map(x=>'<li>'+esc(x)+'</li>').join('')+'</ul><pre>'+esc(JSON.stringify(r.before.definitions,null,2))+'</pre>';
 $('versions').textContent=JSON.stringify(r.manifest,null,2);$('samples').textContent=JSON.stringify(r.samples,null,2);
 const downloads={'report.md':'评估报告','report.json':'完整结果 JSON','manifest.json':'版本登记','events.jsonl':'异常记录','hadoop.log':'Hadoop 日志','execution.json':'执行证据','clean/users.dat':'清洗后用户','clean/movies.dat':'清洗后电影','clean/ratings.dat':'清洗后评分'};
 $('downloads').innerHTML=Object.entries(downloads).map(([f,n])=>`<a href="/api/download?id=${encodeURIComponent(r.task_id)}&file=${encodeURIComponent(f)}" title="下载 ${n}">${DL_ICON}<span>${n}</span></a>`).join('');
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
  taskActive=s.state==='queued'||s.state==='running'; updatePauseBtn();
  $('task-error').hidden=!(s.state==='failed'||s.state==='cancelled');$('task-error').textContent=s.error||'';
  if(s.state==='failed'||s.state==='cancelled')$('task-error').innerHTML=esc(s.error||'')+` <a href="/api/download?id=${s.task_id}&file=hadoop.log">下载诊断日志</a>`;
  if(s.state==='completed'&&rendered!==selected){
   const report=await api('/api/report?id='+selected);
   if(current!==selected)return;
   render(report);rendered=selected;
  }
  if(s.state==='completed'&&completionAsked.has(selected)&&!busy){
   completionAsked.delete(selected);
   await send('请读取刚完成的当前任务报告，解释五维变化、数据处置和评价局限。',true);
  }
  if(s.state==='cancelled') completionAsked.delete(selected);
 }catch(e){$('task-error').hidden=false;$('task-error').textContent='连接暂时失败：'+e.message}
}
async function pause(){
  if(!busy&&!taskActive&&!current) return;
  const tid=current||undefined;
  if(chatAbort) chatAbort.abort();
  try{await api('/api/cancel',{task_id:tid})}catch(_){}
  if(tid){completionAsked.delete(tid);taskActive=false}
  updatePauseBtn();
  bubble('已请求暂停。若已启动 Hadoop，请查看右侧任务状态；可修改请求后再次发送。');
  setBusy(false); await refresh();
}
async function send(text,automatic=false){
  if(busy)return;
  chatAbort=new AbortController();
  setBusy(true);
  bubble(automatic?'任务已完成，正在请 Agent 解读报告…':text,automatic?'assistant':'user');
  try{
    const r=await api('/api/chat',{message:text,session_id:session||undefined,task_id:current||undefined},chatAbort.signal);
    if(r.session_id){session=r.session_id;localStorage.setItem('ml1m-session',session)}
    if(r.cancelled) bubble(r.reply||'已暂停当前请求。');
    else {
      bubble(r.reply);
      if(r.tools&&r.tools.length)bubble('实际调用工具：'+r.tools.join(' → '));
      if(r.task_id&&r.task_id!==current){current=r.task_id;clearResult()}
      if(r.tools&&r.tools.includes('start_pipeline'))completionAsked.add(r.task_id);
    }
  }catch(e){
    if(e.name==='AbortError'){/* pause() already notified */}
    else bubble(e.message,'error');
  }finally{setBusy(false);await refresh()}
}
$('chat-form').addEventListener('submit',e=>{e.preventDefault();const text=$('prompt').value.trim();if(text){$('prompt').value='';send(text)}});
$('pause').onclick=()=>pause();
document.querySelectorAll('[data-prompt]').forEach(b=>b.onclick=()=>{$('prompt').value=b.dataset.prompt;$('prompt').focus()});
$('reset').onclick=()=>{session='';localStorage.removeItem('ml1m-session');$('chat').innerHTML='';bubble('已开始新对话。当前选中的任务仍可继续查询。')};
$('task-select').onchange=e=>{current=e.target.value;clearResult();refresh()};
async function health(){try{const h=await api('/api/health');$('health').textContent='服务在线';$('model-note').textContent=h.model_configured?'模型已配置：'+h.model+'（实际连接以请求结果为准）':'模型尚未配置：请在 lab2/.env 填写服务地址、模型名和密钥。';$('model-note').className='notice'+(h.model_configured?' ready':'')}catch(e){$('health').textContent='服务离线'}}
health();refresh();setInterval(refresh,4000);setInterval(health,30000);
