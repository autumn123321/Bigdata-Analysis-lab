const $=id=>document.getElementById(id);
let current='',session=localStorage.getItem('ml1m-session')||'',rendered='',busy=false,taskActive=false,completionAsked=new Set(),chatAbort=null;
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const names={Accurate:'准确性',Complete:'完整性',Unique:'唯一性','Up-to-date':'时效性',Consistent:'一致性'};
const labels={users:'用户表',movies:'电影表',ratings:'评分表'};
const fmt=n=>n==null?'无法评价':Number(n).toLocaleString('zh-CN',{maximumFractionDigits:4});
async function api(url,body,signal){
  const r=await fetch(url,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),signal}:{signal});
  const data=await r.json();if(!r.ok)throw Error(data.error||data.reason||r.status);return data
}
function updatePauseBtn(){$('pause').hidden=!(busy||taskActive)}
function setBusy(on){busy=!!on;$('send').disabled=busy;if(!busy) chatAbort=null;updatePauseBtn()}
function inline(s){
  return esc(s).replace(/`([^`]+)`/g,'<code>$1</code>').replace(/\*\*([^*]+)\*\*/g,'<strong>$1</strong>')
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
    if(/^```/.test(line)){const code=[];i++;while(i<lines.length&&!/^```/.test(lines[i])){code.push(lines[i]);i++}if(i<lines.length)i++;out.push('<pre><code>'+esc(code.join('\n'))+'</code></pre>');continue}
    if(/^#{1,3} /.test(line)){const level=line.match(/^#+/)[0].length;out.push(`<h${level+1}>`+inline(line.replace(/^#{1,3} /,''))+'</h'+(level+1)+'>');i++;continue}
    if(/^(-{3,}|\*{3,}|_{3,})\s*$/.test(line)){out.push('<hr>');i++;continue}
    if(/^\|.+\|/.test(line)&&i+1<lines.length&&/^\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?\s*$/.test(lines[i+1])){
      const split=row=>row.replace(/^\||\|$/g,'').split('|').map(c=>c.trim());
      const head=split(line);i+=2;const body=[];while(i<lines.length&&/^\|.+\|/.test(lines[i])){body.push(split(lines[i]));i++}
      out.push('<div class="md-table"><table><thead><tr>'+head.map(c=>'<th>'+inline(c)+'</th>').join('')+'</tr></thead><tbody>'+body.map(r=>'<tr>'+r.map(c=>'<td>'+inline(c)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>');continue}
    if(/^([-*+] |\d+\. )/.test(line)){const ordered=/^\d+\. /.test(line);const tag=ordered?'ol':'ul';const items=[];while(i<lines.length&&(ordered?/^\d+\. /.test(lines[i]):/^[-*+] /.test(lines[i]))){items.push('<li>'+inline(lines[i].replace(/^([-*+] |\d+\. )/,''))+'</li>');i++}out.push('<'+tag+'>'+items.join('')+'</'+tag+'>');continue}
    const para=[];while(i<lines.length&&lines[i].trim()&&!/^```/.test(lines[i])&&!/^#{1,3} /.test(lines[i])&&!/^(-{3,}|\*{3,}|_{3,})\s*$/.test(lines[i])&&!/^([-*+] |\d+\. )/.test(lines[i])&&!(/^\|.+\|/.test(lines[i])&&i+1<lines.length&&/^\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?\s*$/.test(lines[i+1]))){para.push(lines[i]);i++}flushPara(para)
  }
  return out.join('')||'<p></p>';
}
function bubble(text,role='assistant'){
  const e=document.createElement('div');
  e.className='bubble '+role+(role==='assistant'?' md':'');
  if(role==='assistant') e.innerHTML=md(text);
  else if(role==='user'){e.textContent=text;e.title='点击填入输入框';e.tabIndex=0;e.addEventListener('click',()=>{$('prompt').value=text;$('prompt').focus()});}
  else e.textContent=text;
  $('chat').append(e);$('chat').scrollTop=$('chat').scrollHeight;
}
const DL_ICON='<svg class="dl-icon" viewBox="0 0 16 16" aria-hidden="true"><path fill="currentColor" d="M8 1a.75.75 0 0 1 .75.75v6.69l2.22-2.22a.75.75 0 1 1 1.06 1.06l-3.5 3.5a.75.75 0 0 1-1.06 0l-3.5-3.5a.75.75 0 0 1 1.06-1.06l2.22 2.22V1.75A.75.75 0 0 1 8 1Zm-5 11.25a.75.75 0 0 0 0 1.5h10a.75.75 0 0 0 0-1.5H3Z"/></svg>';
function clearResult(){rendered='';$('scores').innerHTML='<p class="empty">此任务尚未完成，暂无最终得分。</p>';$('counts').textContent='暂无结果';$('events').textContent='';$('basis').textContent='结果尚未生成。';$('versions').textContent='暂无版本';$('samples').textContent='暂无样例';$('downloads').innerHTML='<p class="empty">任务完成后可在此下载报告与清洗数据。</p>'}
function render(r){
 $('scores').innerHTML=Object.keys(names).map(k=>{
  const d=r.changes[k], up=d>0, down=d<0, cls=up?'up':down?'down':'flat';
  return `<div class="score"><h3>${names[k]}</h3><small>${k}</small>
    <div class="after-block"><span class="lbl">清洗后</span><strong>${fmt(r.after.scores[k])}</strong></div>
    <div class="meta-row"><span class="before">清洗前 ${fmt(r.before.scores[k])}</span>
    <span class="delta ${cls}">变化 ${up?'+':''}${fmt(d)}</span></div></div>`;
 }).join('');
 $('counts').innerHTML='<table><thead><tr><th>数据表</th><th>原始</th><th>保留</th><th>修复*</th><th>去重</th><th>隔离</th></tr></thead><tbody>'+Object.keys(labels).map(t=>{const s=r.before.tables[t]||{};return `<tr><td>${labels[t]}</td>${['records','kept','repaired','deduplicated','quarantined'].map(k=>`<td>${fmt(s[k]||0)}</td>`).join('')}</tr>`}).join('')+'</tbody></table>';
 $('events').innerHTML=r.examples.length?r.examples.map(e=>`<pre>${esc(JSON.stringify(e,null,2))}</pre>`).join(''):'<p class="empty">无异常样例。</p>';
 $('basis').innerHTML='<ul>'+(r.limitations||[]).map(x=>'<li>'+esc(x)+'</li>').join('')+'</ul>';
 $('versions').textContent=JSON.stringify(r.manifest,null,2);$('samples').textContent=JSON.stringify(r.samples,null,2);
 const downloads={'report.md':'评估报告','report.json':'完整结果 JSON','manifest.json':'版本登记','events.jsonl':'异常记录','hadoop.log':'Hadoop 日志','clean/ratings.dat':'清洗后评分'};
 $('downloads').innerHTML=Object.entries(downloads).map(([f,n])=>`<a href="/api/download?id=${encodeURIComponent(r.task_id)}&file=${encodeURIComponent(f)}">${DL_ICON}<span>${n}</span></a>`).join('');
}
function scatterSVG(points,title){
  if(!points||!points.length) return '<p class="empty">无坐标点</p>';
  const xs=points.map(p=>p.xy[0]), ys=points.map(p=>p.xy[1]);
  const minX=Math.min(...xs), maxX=Math.max(...xs), minY=Math.min(...ys), maxY=Math.max(...ys);
  const pad=20,w=420,h=260;
  const sx=v=>pad+((v-minX)/(maxX-minX||1))*(w-2*pad);
  const sy=v=>h-pad-((v-minY)/(maxY-minY||1))*(h-2*pad);
  const colors=['#237759','#3d6ea5','#2a8f9e','#c47b2b','#7a4e9d','#993f33'];
  const dots=points.map(p=>{
    const c=colors[(p.cluster_id_on_reduced??0)%6];
    return `<circle cx="${sx(p.xy[0]).toFixed(1)}" cy="${sy(p.xy[1]).toFixed(1)}" r="3.2" fill="${c}" opacity=".85"><title>U${p.user_id}</title></circle>`;
  }).join('');
  return `<div class="viz"><div class="viz-title">${esc(title)}</div><svg viewBox="0 0 ${w} ${h}" width="100%" height="${h}">${dots}</svg></div>`;
}
async function refreshAnalysis(){
  try{
    const st=await api('/api/analysis/status');
    if(st.state!=='ready'){
      $('analysis-state').textContent='尚未训练分析模型';
      $('analysis-meta').textContent=JSON.stringify(st,null,2);
      $('analysis-downloads').innerHTML='<p class="empty">训练完成后可下载报告。</p>';
      return;
    }
    $('analysis-state').textContent='已就绪 · '+st.analysis_version;
    $('analysis-meta').textContent=JSON.stringify({
      clean_version:st.clean_version, clean_task_id:st.clean_task_id,
      T1:st.T1, T2:st.T2, created_at:st.created_at, algorithms:st.algorithms
    },null,2);
    $('analysis-downloads').innerHTML=`<a href="/api/analysis/download?file=report.json">${DL_ICON}<span>分析报告 JSON</span></a>
      <a href="/api/analysis/download?file=clu_kmeans_labels.json">${DL_ICON}<span>K-Means 群体</span></a>
      <a href="/api/analysis/download?file=red_pca_coords.json">${DL_ICON}<span>PCA 坐标</span></a>`;
  }catch(e){$('analysis-state').textContent='分析状态读取失败';$('analysis-meta').textContent=e.message}
}
async function runClassify(){
  const uid=$('clf-uid').value, mid=$('clf-mid').value;
  $('clf-view').innerHTML='<p class="empty">查询中…</p>';
  try{
    const r=await api(`/api/analysis/classify?user_id=${encodeURIComponent(uid)}&movie_id=${encodeURIComponent(mid)}`);
    if(r.state!=='ok'){$('clf-view').innerHTML=`<p class="error">${esc(r.reason||'不可用')}</p>`;return}
    const rows=(r.predictions||[]).map(p=>`<tr>
      <td>${esc(p.display_name)}</td><td>${esc(p.predicted_class)}</td>
      <td>${fmt(p.positive_probability)}</td><td>${fmt(p.threshold)}</td>
      <td>${fmt(p.metrics_validation?.f1)}</td><td>${fmt(p.metrics_validation?.pr_auc)}</td>
      <td><code>${esc(p.model_version)}</code></td></tr>`).join('');
    $('clf-view').innerHTML=`<p class="fine">用户 ${r.user_id} · 电影 ${r.movie_id} ${esc(r.movie_title||'')} · ${esc(r.movie_genres||'')}<br>
      特征时点：${esc(r.feature_time_mode)} · 分析版本 ${esc(r.analysis_version)} · 清洗 ${esc(r.clean_version)}</p>
      <table><thead><tr><th>算法</th><th>预测</th><th>正类概率</th><th>阈值</th><th>验证 F1</th><th>验证 PR-AUC</th><th>模型版本</th></tr></thead><tbody>${rows}</tbody></table>`;
  }catch(e){$('clf-view').innerHTML=`<p class="error">${esc(e.message)}</p>`}
}
async function runCluster(){
  const uid=$('clu-uid').value;
  $('clu-view').innerHTML='<p class="empty">查询中…</p>';
  try{
    const r=await api(`/api/analysis/cluster?user_id=${encodeURIComponent(uid)}`);
    if(r.state!=='ok'){$('clu-view').innerHTML=`<p class="error">${esc(r.reason||'不可用')}</p>`;return}
    const blocks=(r.algorithms||[]).map(block=>{
      const row=block.results?.[0];
      if(!row||row.state!=='ok') return `<div class="algo-block"><h3>${esc(block.display_name)}</h3><p class="error">${esc(row?.reason||'不可用')}</p></div>`;
      const g=row.group_summary||{};
      return `<div class="algo-block"><h3>${esc(block.display_name)} · 群体 ${g.cluster_id}</h3>
        <p class="fine">规模 ${fmt(g.size)} · 均分 ${fmt(g.mean_avg_rating)} · 历史条数均值 ${fmt(g.mean_rating_count)}
        · silhouette ${fmt(block.metrics?.silhouette)} · <code>${esc(block.model_version)}</code></p>
        <p>代表类型：${(g.top_genres||[]).map(x=>esc(x.genre)+'('+x.users+')').join('、')||'无'}</p>
        <p class="fine">样例用户：${(g.sample_user_ids||[]).join(', ')}</p></div>`;
    }).join('');
    $('clu-view').innerHTML=`<p class="fine">分析 ${esc(r.analysis_version)} · 清洗 ${esc(r.clean_version)}</p>${blocks}`;
  }catch(e){$('clu-view').innerHTML=`<p class="error">${esc(e.message)}</p>`}
}
async function runReduce(){
  $('red-view').innerHTML='<p class="empty">查询中…</p>';
  try{
    const r=await api('/api/analysis/reduce?limit=120');
    if(r.state!=='ok'){$('red-view').innerHTML=`<p class="error">${esc(r.reason||'不可用')}</p>`;return}
    const blocks=(r.algorithms||[]).map(block=>{
      const cc=block.cluster_compare||{};
      return `<div class="algo-block"><h3>${esc(block.display_name)}</h3>
        <p class="fine">${block.original_dims} → ${block.reduced_dims} 维 · 累计方差 ${fmt(block.cumulative_variance)}
        · 训练 ${fmt(block.train_seconds)}s · 标签一致率 ${fmt(cc.label_agreement)}
        · 原 silhouette ${fmt(cc.metrics_original?.silhouette)} / 降维后 ${fmt(cc.metrics_reduced?.silhouette)}
        · <code>${esc(block.model_version)}</code></p>
        <p class="fine">${esc(block.memory_note||'')}</p>
        ${scatterSVG(block.points, block.display_name+' 二维投影（颜色=降维空间 K-Means）')}</div>`;
    }).join('');
    $('red-view').innerHTML=`<p class="fine">分析 ${esc(r.analysis_version)} · 清洗 ${esc(r.clean_version)}</p>${blocks}`;
  }catch(e){$('red-view').innerHTML=`<p class="error">${esc(e.message)}</p>`}
}
async function refresh(){
 try{
  const all=await api('/api/tasks');
  if(!current&&all.length)current=all[0].task_id;
  $('task-select').innerHTML=all.length?all.map(s=>`<option value="${esc(s.task_id)}" ${s.task_id===current?'selected':''}>${esc(s.task_id)} · ${esc(s.state)}</option>`).join(''):'<option>暂无任务</option>';
  if(!current){await refreshAnalysis();return}
  const selected=current;
  const s=all.find(x=>x.task_id===selected)||await api('/api/task?id='+selected);
  if(current!==selected)return;
  $('task-state').textContent=s.stage;$('progress').value=s.progress;
  $('task-meta').textContent=`${s.task_id} · ${s.state} · 更新于 ${new Date(s.updated_at).toLocaleString()}`;
  taskActive=s.state==='queued'||s.state==='running'; updatePauseBtn();
  $('task-error').hidden=!(s.state==='failed'||s.state==='cancelled');$('task-error').textContent=s.error||'';
  if(s.state==='failed'||s.state==='cancelled')$('task-error').innerHTML=esc(s.error||'')+` <a href="/api/download?id=${s.task_id}&file=hadoop.log">下载诊断日志</a>`;
  if(s.state==='completed'&&rendered!==selected){const report=await api('/api/report?id='+selected);if(current!==selected)return;render(report);rendered=selected}
  if(s.state==='completed'&&completionAsked.has(selected)&&!busy){completionAsked.delete(selected);await send('请读取刚完成的当前任务报告，解释五维变化、数据处置和评价局限。',true)}
  if(s.state==='cancelled') completionAsked.delete(selected);
  await refreshAnalysis();
 }catch(e){$('task-error').hidden=false;$('task-error').textContent='连接暂时失败：'+e.message}
}
async function pause(){
  if(!busy&&!taskActive&&!current) return;
  const tid=current||undefined;
  if(chatAbort) chatAbort.abort();
  try{await api('/api/cancel',{task_id:tid})}catch(_){}
  if(tid){completionAsked.delete(tid);taskActive=false}
  updatePauseBtn();bubble('已请求暂停。');setBusy(false);await refresh();
}
async function send(text,automatic=false){
  if(busy)return;
  chatAbort=new AbortController();setBusy(true);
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
      if(r.tools&&(r.tools.includes('train_analysis')||r.tools.includes('classify_high_rating')||r.tools.includes('cluster_users')||r.tools.includes('reduce_users'))){
        await refreshAnalysis();
      }
    }
  }catch(e){if(e.name!=='AbortError') bubble(e.message,'error')}
  finally{setBusy(false);await refresh()}
}
$('chat-form').addEventListener('submit',e=>{e.preventDefault();const text=$('prompt').value.trim();if(text){$('prompt').value='';send(text)}});
$('pause').onclick=()=>pause();
document.querySelectorAll('[data-prompt]').forEach(b=>b.onclick=()=>{$('prompt').value=b.dataset.prompt;$('prompt').focus()});
$('reset').onclick=()=>{session='';localStorage.removeItem('ml1m-session');$('chat').innerHTML='';bubble('已开始新对话。')};
$('task-select').onchange=e=>{current=e.target.value;clearResult();refresh()};
$('clf-run').onclick=()=>runClassify();
$('clu-run').onclick=()=>runCluster();
$('red-run').onclick=()=>runReduce();
$('train-btn').onclick=async()=>{
  $('analysis-state').textContent='训练已提交…';
  try{const r=await api('/api/analysis/train',{});bubble('训练请求：'+JSON.stringify(r));}
  catch(e){bubble(e.message,'error')}
  setTimeout(refreshAnalysis,2000);setTimeout(refreshAnalysis,8000);
};
async function health(){try{const h=await api('/api/health');$('health').textContent='服务在线';$('model-note').textContent=h.model_configured?'模型已配置：'+h.model+'（实际连接以请求结果为准）':'模型尚未配置：请在 .env 填写服务地址、模型名和密钥。';$('model-note').className='notice'+(h.model_configured?' ready':'')}catch(e){$('health').textContent='服务离线'}}
health();refresh();setInterval(refresh,4000);setInterval(health,30000);
