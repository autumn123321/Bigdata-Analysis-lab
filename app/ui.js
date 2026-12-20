const $=id=>document.getElementById(id);
let current='',session=localStorage.getItem('ml1m-session')||'',rendered='',busy=false,taskActive=false,completionAsked=new Set(),chatAbort=null;
let analysisVersion='',analysisLimitations=[],lastClf=null,lastClu=null,lastRed=null;
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const names={Accurate:'准确性',Complete:'完整性',Unique:'唯一性','Up-to-date':'时效性',Consistent:'一致性'};
const labels={users:'用户表',movies:'电影表',ratings:'评分表'};
const fmt=n=>n==null?'无法评价':Number(n).toLocaleString('zh-CN',{maximumFractionDigits:4});
const chip=(label,value)=>`<span class="meta-chip"><b>${esc(label)}</b><span>${value}</span></span>`;
const day=v=>v==null?'—':new Date(v*1000).toLocaleDateString('zh-CN');
const timeMode={train_period_aggregate:'训练期聚合'};
const versionChips=(r,extra='')=>`<div class="meta-row">${chip('分析版本','<code>'+esc(r.analysis_version)+'</code>')}${chip('清洗版本','<code>'+esc(r.clean_version)+'</code>')}${extra}</div>`;
async function api(url,body,signal){
  const r=await fetch(url,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),signal}:{signal});
  const data=await r.json();if(!r.ok)throw Error(data.error||data.reason||r.status);return data
}
function updatePauseBtn(){$('pause').hidden=!(busy||taskActive)}
function setBusy(on){
  busy=!!on;
  $('send').disabled=busy;
  $('reset').disabled=busy;
  $('send-label').textContent=busy?'等待 Agent…':'发送';
  if(!busy) chatAbort=null;
  updatePauseBtn();
}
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
function scatterSVG(points,title,id){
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
  return `<div class="viz"><div class="viz-title">${esc(title)}</div><svg id="${esc(id||'')}" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="100%" height="${h}"><rect width="${w}" height="${h}" fill="#ffffff"/>${dots}</svg></div>`;
}
function downloadSVG(svg,name){
  if(!svg)return;
  const clone=svg.cloneNode(true);
  clone.setAttribute('xmlns','http://www.w3.org/2000/svg');
  const data='<?xml version="1.0" encoding="UTF-8"?>\n'+new XMLSerializer().serializeToString(clone);
  const blob=new Blob([data],{type:'image/svg+xml;charset=utf-8'});
  const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=name;a.click();URL.revokeObjectURL(a.href);
}
const dimLabel=n=>{
  if(n.startsWith('genre_pref_'))return '题材偏好·'+n.slice(11);
  return {user_avg:'历史均分',log_rating_cnt:'评分数（对数）',age_code:'年龄编码',gender_M:'性别·男',gender_F:'性别·女',occupation:'职业编码'}[n]||n;
};
function profileHTML(p){
  if(!p)return '';
  if(p.state!=='ok')return `<p class="fine">用户画像：${esc(p.reason||'不可用')}</p>`;
  const genres=(p.top_genres||[]).map(g=>g.genre||g).slice(0,3).join('、')||'—';
  const rows=(p.dimensions||[]).map(d=>`<tr><td>${esc(dimLabel(d.name))}</td><td>${fmt(d.value)}</td></tr>`).join('');
  return `<details class="profile"><summary>用户画像样例（${(p.dimensions||[]).length} 维，训练期）</summary>
    <div class="meta-row">${chip('评分数',fmt(p.rating_count))}${chip('平均评分',fmt(p.avg_rating))}${chip('代表类型',esc(genres))}</div>
    <div class="scroll"><table><thead><tr><th>画像维度</th><th>取值</th></tr></thead><tbody>${rows}</tbody></table></div>
  </details>`;
}
function switchView(name){
  const titles={
    graph:['迭代三','电影知识图谱','从训练期评分探索电影关系、推荐、社区与链接排名。'],
    clean:['迭代一','数据清洗','查看清洗任务、质量评估与结果文件。'],
    analysis:['迭代二','用户行为分析','查看高分预测、用户群体和降维结果。']
  };
  const [iteration,title,description]=titles[name];
  $('workspace-label').textContent='MovieLens 1M / '+iteration;
  $('workspace-title').textContent=title;
  $('workspace-desc').textContent=description;
  document.querySelectorAll('[data-view]').forEach(s=>{s.hidden=s.dataset.view!==name});
  for(const view of Object.keys(titles)){
    const tab=$('tab-'+view);
    tab.classList.toggle('active',name===view);
    if(name===view)tab.setAttribute('aria-current','page');
    else tab.removeAttribute('aria-current');
  }
}
function downloadJSON(obj,name){
  if(!obj){bubble('暂无可下载结果，请先执行对应查询。');return}
  const blob=new Blob([JSON.stringify(obj,null,2)],{type:'application/json'});
  const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=name;a.click();URL.revokeObjectURL(a.href);
}
function limitsHTML(){
  return analysisLimitations.length?`<details><summary>适用限制（${analysisLimitations.length} 条）</summary><ul>${analysisLimitations.map(x=>'<li>'+esc(x)+'</li>').join('')}</ul></details>`:'';
}
function renderAnalysisOverview(r){
  const el=$('analysis-overview');el.className='';
  const cls=Object.values(r.classification||{}).map(c=>`<tr><td>${esc(c.display_name)}</td><td>${fmt(c.threshold)}</td><td>${fmt(c.metrics_validation?.f1)}</td><td>${fmt(c.metrics_validation?.pr_auc)}</td><td>${fmt(c.metrics_test?.f1)}</td><td>${fmt(c.metrics_test?.pr_auc)}</td><td><code>${esc(c.model_version)}</code></td></tr>`).join('');
  const clu=Object.values(r.clustering||{}).map(c=>`<tr><td>${esc(c.display_name)}</td><td>${fmt(c.metrics?.n_clusters)}</td><td>${fmt(c.metrics?.silhouette)}</td><td>${fmt(c.metrics?.davies_bouldin)}</td><td>${fmt(c.metrics?.calinski_harabasz)}</td><td>${fmt(c.train_seconds)}s</td><td><code>${esc(c.model_version)}</code></td></tr>`).join('');
  const red=Object.values(r.reduction||{}).map(c=>{const cc=c.cluster_compare||{};return `<tr><td>${esc(c.display_name)}</td><td>${c.preprocess?(c.preprocess.centered?'中心化 + 除标准差':'不中心化 · 仅除标准差'):'—'}</td><td>${c.original_dims} → ${c.reduced_dims}</td><td>${fmt(c.cumulative_variance)}</td><td>${fmt(cc.label_agreement)}</td><td>${fmt(cc.metrics_original?.silhouette)} → ${fmt(cc.metrics_reduced?.silhouette)}</td><td>${fmt(c.train_seconds)}s</td><td><code>${esc(c.model_version)}</code></td></tr>`}).join('');
  el.innerHTML=`<span class="meta-title">版本链与时间切分</span>
    <div class="meta-row">
      ${chip('分析版本','<code>'+esc(r.analysis_version)+'</code>')}
      ${chip('清洗版本','<code>'+esc(r.clean_version)+'</code>')}
      ${chip('清洗规则',esc(r.rules_version||'—'))}
      ${chip('T1 切分点',day(r.T1))}
      ${chip('T2 切分点',day(r.T2))}
    </div>
    <span class="meta-title">数据规模</span>
    <div class="meta-row">
      ${chip('训练事件',fmt(r.train_events_used))}
      ${chip('验证事件',fmt(r.valid_events))}
      ${chip('测试事件',fmt(r.test_events))}
      ${chip('画像用户',fmt(r.n_profile_users))}
      ${chip('生成时间',esc((r.created_at||'').replace('T',' ').slice(0,19)))}
    </div>
    <p class="fine">切分策略：${esc(r.split_policy||'')}</p>
  <h3>分类对照</h3>
  <table><thead><tr><th>算法</th><th>阈值</th><th>验证 F1</th><th>验证 PR-AUC</th><th>测试 F1</th><th>测试 PR-AUC</th><th>模型版本</th></tr></thead><tbody>${cls}</tbody></table>
  <h3>聚类对照</h3>
  <table><thead><tr><th>算法</th><th>簇数</th><th title="轮廓系数（Silhouette）：衡量簇内紧密、簇间分离程度，取值 -1~1，越大越好">轮廓系数</th><th title="Davies-Bouldin 指数：簇内散度与簇间距离的比值，越小越好">DB 指数</th><th title="Calinski-Harabasz 指数：簇间方差与簇内方差之比，越大越好">CH 指数</th><th>训练耗时</th><th>模型版本</th></tr></thead><tbody>${clu}</tbody></table>
  <h3>降维对照（KMeans k=6 压缩前后）</h3>
  <table><thead><tr><th>算法</th><th>预处理</th><th>维数</th><th>累计方差</th><th>标签一致率</th><th>轮廓系数 前→后</th><th>训练耗时</th><th>模型版本</th></tr></thead><tbody>${red}</tbody></table>
  ${limitsHTML()}`;
}
async function refreshAnalysis(){
  try{
    const st=await api('/api/analysis/status');
    if(st.state!=='ready'){
      analysisVersion='';analysisLimitations=[];
      let state='尚未训练分析模型',detail=JSON.stringify(st,null,2);
      if(st.training==='running'){state='分析模型训练中…';detail='训练完成前不展示指标。'}
      else if(st.training==='failed'){state='分析模型训练失败';detail=st.training_error||'训练中断，请查看服务端日志。'}
      else if(st.training==='completed'){state='训练未生成可用结果';detail=st.last_train?.reason||'训练未返回可用结果。'}
      $('analysis-state').textContent=state;
      $('analysis-meta').textContent=detail;
      $('analysis-overview').className='empty';$('analysis-overview').textContent='训练完成后展示真实指标、版本与适用限制。';
      $('analysis-downloads').innerHTML='<p class="empty">训练完成后可下载报告。</p>';
      return;
    }
    $('analysis-state').textContent='已就绪 · '+st.analysis_version;
    $('analysis-meta').textContent=JSON.stringify({
      clean_version:st.clean_version, clean_task_id:st.clean_task_id,
      T1:st.T1, T2:st.T2, created_at:st.created_at, algorithms:st.algorithms
    },null,2);
    if(analysisVersion!==st.analysis_version){
      const r=await api('/api/analysis/report');
      analysisVersion=st.analysis_version;
      analysisLimitations=r.limitations||[];
      renderAnalysisOverview(r);
    }
    const files=[['report.json','分析报告 JSON'],['clf_decision_tree.joblib','决策树模型'],['clf_logistic_regression.joblib','逻辑回归模型'],
      ['clu_kmeans_labels.json','K-Means 群体'],['clu_agglomerative_labels.json','层次聚类群体'],
      ['red_pca_coords.json','PCA 坐标'],['red_truncated_svd_coords.json','SVD 坐标'],
      ['profiles.joblib','用户画像矩阵'],['features.joblib','特征与统计']];
    $('analysis-downloads').innerHTML=files.map(([f,n])=>`<a href="/api/analysis/download?file=${encodeURIComponent(f)}">${DL_ICON}<span>${n}</span></a>`).join('');
  }catch(e){$('analysis-state').textContent='分析状态读取失败';$('analysis-meta').textContent=e.message}
}
async function runClassify(){
  const uid=$('clf-uid').value, mid=$('clf-mid').value;
  $('clf-view').className='empty';$('clf-view').innerHTML='<p class="empty">查询中…</p>';
  try{
    const r=await api(`/api/analysis/classify?user_id=${encodeURIComponent(uid)}&movie_id=${encodeURIComponent(mid)}`);
    if(r.state!=='ok'){lastClf=null;$('clf-view').innerHTML=`<p class="error">${esc(r.reason||'不可用')}</p>`;return}
    lastClf=r;$('clf-view').className='';
    const rows=(r.predictions||[]).map(p=>`<tr>
      <td>${esc(p.display_name)}</td><td>${esc(p.predicted_class)}</td>
      <td>${fmt(p.positive_probability)}</td><td>${fmt(p.threshold)}</td>
      <td>${fmt(p.metrics_validation?.f1)}</td><td>${fmt(p.metrics_validation?.pr_auc)}</td>
      <td><code>${esc(p.model_version)}</code></td></tr>`).join('');
    $('clf-view').innerHTML=`<div class="subject"><b>用户 ${esc(r.user_id)} → 电影 ${esc(r.movie_id)}</b><span>${esc(r.movie_title||'')}${r.movie_genres?' · '+esc(r.movie_genres):''}</span></div>
      <div class="meta-row">
        ${chip('特征时点',timeMode[r.feature_time_mode]||esc(r.feature_time_mode||'—'))}
        ${chip('分析版本','<code>'+esc(r.analysis_version)+'</code>')}
        ${chip('清洗版本','<code>'+esc(r.clean_version)+'</code>')}
      </div>
      <table><thead><tr><th>算法</th><th>预测</th><th>正类概率</th><th>阈值</th><th>验证 F1</th><th>验证 PR-AUC</th><th>模型版本</th></tr></thead><tbody>${rows}</tbody></table>
      ${limitsHTML()}`;
  }catch(e){$('clf-view').innerHTML=`<p class="error">${esc(e.message)}</p>`}
}
async function runCluster(){
  const uid=$('clu-uid').value, algo=$('clu-algo').value, k=$('clu-k').value;
  $('clu-view').className='empty';$('clu-view').innerHTML='<p class="empty">查询中…</p>';
  const p=new URLSearchParams({user_id:uid});
  if(algo)p.set('algo',algo);
  if(k)p.set('n_clusters',k);
  try{
    const r=await api('/api/analysis/cluster?'+p.toString());
    if(r.state!=='ok'){lastClu=null;$('clu-view').innerHTML=`<p class="error">${esc(r.reason||'不可用')}</p>`;return}
    lastClu=r;$('clu-view').className='';
    let prof=null;
    try{prof=await api('/api/analysis/profile?user_id='+encodeURIComponent(uid))}catch(_){}
    const blocks=(r.algorithms||[]).map(block=>{
      const row=block.results?.[0];
      if(!row||row.state!=='ok') return `<div class="algo-block"><h3>${esc(block.display_name)}</h3><p class="error">${esc(row?.reason||'不可用')}</p></div>`;
      const g=row.group_summary||{};
      const genres=(g.top_genres||[]).map(x=>x.genre||x);
      const explain=`该群体共 ${fmt(g.size)} 人，历史平均评分 ${fmt(g.mean_avg_rating)}，人均 ${fmt(g.mean_rating_count)} 条；偏好${genres.slice(0,3).join('、')||'无集中题材'}。`;
      return `<div class="algo-block"><h3>${esc(block.display_name)} · 群体 ${g.cluster_id}</h3>
        <div class="meta-row">
          ${chip('群体规模',fmt(g.size))}
          ${chip('平均评分',fmt(g.mean_avg_rating))}
          ${chip('人均评分数',fmt(g.mean_rating_count))}
          ${chip('簇数',fmt(block.params?.n_clusters))}
          ${chip('轮廓系数',fmt(block.metrics?.silhouette))}
          ${chip('模型版本','<code>'+esc(block.model_version)+'</code>')}
        </div>
        <p>代表类型：${genres.map((x,i)=>esc(x)+'('+(g.top_genres?.[i]?.users??'—')+')').join('、')||'无'}</p>
        <p class="explain"><b>群体解释（统计描述）</b>：${esc(explain)}</p>
        <p class="fine">样例用户：${(g.sample_user_ids||[]).join(', ')}</p></div>`;
    }).join('');
    $('clu-view').innerHTML=versionChips(r,chip('计算方式',r.on_demand?'按需重算（未写入登记产物）':'登记结果'))+blocks+profileHTML(prof)+limitsHTML();
  }catch(e){$('clu-view').innerHTML=`<p class="error">${esc(e.message)}</p>`}
}
async function runReduce(){
  $('red-view').className='empty';$('red-view').innerHTML='<p class="empty">查询中…</p>';
  const p=new URLSearchParams({limit:'120'});
  const dims=$('red-dims').value, vt=$('red-var').value, ca=$('red-clu').value, nk=$('red-k').value;
  if(dims) p.set('n_components',dims);
  if(vt) p.set('variance_threshold',vt);
  if(ca) p.set('cluster_algo',ca);
  if(nk) p.set('n_clusters',nk);
  try{
    const r=await api('/api/analysis/reduce?'+p.toString());
    if(r.state!=='ok'){lastRed=null;$('red-view').innerHTML=`<p class="error">${esc(r.reason||'不可用')}</p>`;return}
    lastRed=r;$('red-view').className='';
    const blocks=(r.algorithms||[]).map((block,i)=>{
      const cc=block.cluster_compare||{};
      const prm=block.params||{};
      return `<div class="algo-block"><div class="algo-head"><h3>${esc(block.display_name)}</h3><button class="ghost dl-svg" data-svg="red-svg-${i}" data-name="reduction_${esc(block.algo)}.svg" type="button">下载图表</button></div>
        <div class="meta-row">
          ${chip('维数',block.original_dims+' → '+block.reduced_dims)}
          ${chip('预处理',block.preprocess?(block.preprocess.centered?'中心化 + 除标准差':'不中心化 · 仅除标准差'):'—')}
          ${chip('累计方差',fmt(block.cumulative_variance))}
          ${chip('训练耗时',fmt(block.train_seconds)+' s')}
          ${chip('对照聚类',esc(cc.cluster_algo||'kmeans')+' · k='+(cc.k??cc.kmeans_k??'—'))}
          ${chip('标签一致率',fmt(cc.label_agreement))}
          ${chip('轮廓系数 前→后',fmt(cc.metrics_original?.silhouette)+' → '+fmt(cc.metrics_reduced?.silhouette))}
          ${chip('模型版本','<code>'+esc(block.model_version)+'</code>')}
        </div>
        <p class="fine">${esc(block.memory_note||'')}${prm.variance_threshold!=null?' · 保留阈值 '+fmt(prm.variance_threshold):''}${block.preprocess?' · 预处理：'+esc(block.preprocess.note):''}${block.preprocess&&!block.preprocess.centered?' · 未中心化时前几个主成分主要捕捉均值方向，累计方差不能与 PCA 直接比较':''}</p>
        ${scatterSVG(block.points, block.display_name+' 二维投影（颜色=降维空间聚类）','red-svg-'+i)}</div>`;
    }).join('');
    $('red-view').innerHTML=versionChips(r,chip('计算方式',r.on_demand?'按需重算（未写入登记产物）':'登记结果'))+blocks;
    $('red-view').querySelectorAll('.dl-svg').forEach(b=>b.onclick=()=>downloadSVG(document.getElementById(b.dataset.svg),b.dataset.name));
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
      if(r.task_id&&r.task_id!==current){current=r.task_id;clearResult();switchView('clean')}
      if(r.tools&&r.tools.includes('start_pipeline'))completionAsked.add(r.task_id);
      if(r.tools&&(r.tools.includes('train_analysis')||r.tools.includes('classify_high_rating')||r.tools.includes('cluster_users')||r.tools.includes('reduce_users'))){
        switchView('analysis');
        await refreshAnalysis();
      }
      if(r.graph_results?.length) await graphChatResults(r.graph_results);
    }
  }catch(e){
    if(e.name!=='AbortError'){
      if(!automatic&&!$('prompt').value) $('prompt').value=text;
      bubble(e.message,'error');
    }
  }
  finally{setBusy(false);await refresh()}
}
$('chat-form').addEventListener('submit',e=>{
  e.preventDefault();
  const text=$('prompt').value.trim();
  if(!busy&&text){$('prompt').value='';send(text)}
});
$('prompt').addEventListener('keydown',e=>{
  if(e.key==='Enter'&&(e.ctrlKey||e.metaKey)&&!e.isComposing){
    e.preventDefault();
    if(!busy)$('chat-form').requestSubmit();
  }
});
const agentNarrow=matchMedia('(max-width: 1080px)');
function closeAgent(restoreFocus=true){
  $('agent-panel').removeAttribute('data-open');
  if(agentNarrow.matches){
    $('agent-toggle').setAttribute('aria-expanded','false');
    if(restoreFocus)$('agent-toggle').focus();
  }else{
    $('agent-toggle').removeAttribute('aria-expanded');
  }
}
$('agent-toggle').onclick=()=>{
  if(agentNarrow.matches){
    if($('agent-panel').hasAttribute('data-open')){closeAgent();return}
    $('agent-panel').setAttribute('data-open','');
    $('agent-toggle').setAttribute('aria-expanded','true');
  }
  $('prompt').focus();
};
$('agent-close').onclick=()=>closeAgent();
$('agent-panel').addEventListener('keydown',e=>{
  if(e.key==='Escape'&&agentNarrow.matches)closeAgent();
});
agentNarrow.addEventListener('change',()=>closeAgent(false));
closeAgent(false);
$('agent-results').onclick=()=>{
  closeAgent(false);
  switchView('graph');
  $('kg-output').focus({preventScroll:true});
  $('graph-lab').scrollIntoView({block:'start'});
};
$('pause').onclick=()=>pause();
document.querySelectorAll('[data-prompt]').forEach(b=>b.onclick=()=>{$('prompt').value=b.dataset.prompt;$('prompt').focus()});
$('reset').onclick=()=>{
  session='';
  localStorage.removeItem('ml1m-session');
  $('chat').innerHTML='';
  $('agent-results').hidden=true;
  bubble('已开始新对话。');
  $('prompt').focus();
};
$('task-select').onchange=e=>{current=e.target.value;clearResult();refresh()};
$('clf-run').onclick=()=>runClassify();
$('clu-run').onclick=()=>runCluster();
$('red-run').onclick=()=>runReduce();
$('clf-dl').onclick=()=>downloadJSON(lastClf,'classify_result.json');
$('clu-dl').onclick=()=>downloadJSON(lastClu,'cluster_result.json');
$('red-dl').onclick=()=>downloadJSON(lastRed,'reduce_result.json');
$('tab-clean').onclick=()=>switchView('clean');
$('tab-analysis').onclick=()=>switchView('analysis');
document.querySelector('.site-header .tabs').addEventListener('click',e=>{
  if(e.target.closest('.tab'))window.scrollTo(0,0);
});
$('train-btn').onclick=async()=>{
  switchView('analysis');
  $('analysis-state').textContent='训练已提交…';
  try{const r=await api('/api/analysis/train',{});bubble('训练请求：'+JSON.stringify(r));}
  catch(e){bubble(e.message,'error')}
  setTimeout(refreshAnalysis,2000);setTimeout(refreshAnalysis,8000);
};
async function health(){
  try{
    const h=await api('/api/health');
    $('health').textContent='服务在线';
    $('health').dataset.state='online';
    $('model-note').textContent=h.model_configured?h.model+' · 已配置':'请在 .env 配置模型服务。';
    $('model-note').className='notice'+(h.model_configured?' ready':'');
  }catch(e){
    $('health').textContent='服务离线';
    $('health').dataset.state='offline';
    $('model-note').textContent='暂时无法连接本地服务。';
    $('model-note').className='notice';
  }
}
health();refresh();setInterval(refresh,4000);setInterval(health,30000);
