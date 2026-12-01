const kgFamilies = {
  rec: ['recommend_content', 'recommend_item_cf'],
  comm: ['community_kmeans', 'community_ward'],
  link: ['link_pagerank', 'link_random_walk']
};
const kgNames = {
  recommend_content: '基于内容的推荐', recommend_item_cf: 'Item–Item 协同过滤',
  community_kmeans: '邻接相似度 K-Means', community_ward: 'Ward 凝聚式聚类',
  link_pagerank: 'PageRank', link_random_walk: '有限步随机游走'
};
const kgLabels = {
  user_id:'用户',movie_id:'电影',genre:'主题',exclude_genres:'排除类型',exclude_movies:'排除电影',
  limit:'返回数量',like_rating:'喜欢阈值',exclude_seen:'排除已评',n_clusters:'社区数',community_id:'目标社区',
  embedding_dims:'邻接向量维数',svd_seed:'SVD 种子',kmeans_seed:'K-Means 种子',n_init:'初始尝试次数',
  linkage:'合并方式',steps:'游走步数',damping:'阻尼系数',tolerance:'收敛阈值',max_iter:'迭代上限',
  modularity:'加权模块度',internal_weight_fraction:'社区内边权占比',nodes:'有连接的节点数',edges:'无向边数',
  components:'连通分量',iterations:'实际迭代次数',last_L1_change:'最后两轮 L1 差',probability_sum:'概率总和'
};
let kgVersion = '', kgResults = [], kgBusy = false, graphGeneration = 0;
const kgJSON = x => '<pre>'+esc(JSON.stringify(x,null,2))+'</pre>';
const kgDetail = (label,html) => '<details><summary>'+esc(label)+'</summary>'+html+'</details>';
const kgTool = (tool,args={}) => api('/api/graph/tool',{tool,args});
const kgTime = ts => new Date(ts*1000).toISOString().replace('T',' ').replace('.000Z',' UTC');
const kgNumber = n => Number(n).toLocaleString('zh-CN',{maximumSignificantDigits:6});
const kgPair = (label,value) => chip(label,esc(value));
function graphButtons(){
  document.querySelectorAll('.kg-action').forEach(b=>b.disabled=!kgVersion||kgBusy);
  $('kg-build').disabled=kgBusy;
}
async function kgStatus(){
  let r;
  try { r=await api('/api/graph/status'); } catch(e) {r={reason:e.message};}
  const previous=kgVersion;
  kgVersion=r.state==='ready'?r.graph_version:'';
  if(previous!==kgVersion){
    graphGeneration++;
    kgResults=[];
    $('kg-output').textContent=kgVersion?'可运行算法对照。':'图谱不可用。';
    $('kg-network').textContent=kgVersion?'选择实体后点击「定位节点」。':'等待图谱校验。';
  }
  graphButtons();
  if(!kgVersion){$('kg-status').innerHTML='<p class="error">'+esc(r.reason)+'</p>';return;}
  const c=r.coverage, e=r.entities, rel=r.relations, v=r.validation;
  $('kg-status').innerHTML='<p class="kg-ready">校验通过 · '+esc(kgVersion)+'</p><div class="meta-row">'+
    [kgPair('训练用户',fmt(e.users)+' / '+fmt(c.clean_users)),kgPair('训练电影',fmt(e.movies)+' / '+fmt(c.clean_movies)),
     kgPair('类型',e.genres),kgPair('评分边',fmt(rel.rated)),kgPair('类型边',fmt(rel.has_genre)),kgPair('已关联画像',fmt(c.profiles))].join('')+
    '</div><p class="fine">训练截止 '+esc(kgTime(r.T1))+' · 验证截止 '+esc(kgTime(r.T2))+'</p>'+
    kgDetail('版本、覆盖与校验证据',
      '<p>清洗 '+esc(r.clean_version)+' · 分析 '+esc(r.analysis_version)+'</p><p>投影含 '+fmt(c.connected_movies)+' 部有连接的电影、'+fmt(r.projection.edges)+' 条无向边。验证期 '+fmt(c.validation_ratings)+' 条、测试期 '+fmt(c.test_ratings)+' 条评分仅用于离线评价。</p><p>重复训练评分 '+v.duplicate_training_events+' 条，悬空端点 '+v.dangling_endpoints+' 个。最近一条训练评分为 '+esc(kgTime(v.max_train_timestamp))+'。</p>'+kgJSON(r));
}
function kgSvg(nodes,edges,positions,w,h,small=false){
  const colors=['#26765d','#a66c29','#496ea3','#8963a0','#397f88','#a44d54','#607b3d','#92694b'];
  const lines=edges.map((e,i)=>{
    const a=positions[e.start],b=positions[e.end];
    return '<g class="kg-edge" tabindex="0" role="button" data-edge="'+i+'"><title>'+esc(e.relation)+'</title><line x1="'+a.x+'" y1="'+a.y+'" x2="'+b.x+'" y2="'+b.y+'"/><line class="hit" x1="'+a.x+'" y1="'+a.y+'" x2="'+b.x+'" y2="'+b.y+'"/></g>';
  });
  const points=nodes.map((n,i)=>{
    const p=positions[n.id],color=colors[n.color%colors.length],label=small?String(n.key):n.label.length>25?n.label.slice(0,24)+'…':n.label;
    return '<g class="kg-node" tabindex="0" role="button" data-node="'+i+'" transform="translate('+p.x+','+p.y+')"><title>'+esc(n.label)+'</title><circle r="'+(small?5:6)+'" fill="'+color+'"/><text x="9" y="4">'+esc(label)+'</text></g>';
  });
  return '<svg aria-label="可交互的局部关系图" viewBox="0 0 '+w+' '+h+'" class="kg-svg">'+lines.join('')+points.join('')+'</svg>';
}
function kgClicks(el,nodes,edges,handle){
  function activate(e){
    const target=e.target.closest('[data-node],[data-edge]');
    if(!target)return;
    const isNode=target.dataset.node!==undefined;
    handle(isNode?nodes[Number(target.dataset.node)]:edges[Number(target.dataset.edge)],isNode);
  }
  el.onclick=activate;
  el.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();activate(e);}};
}
function showNetwork(r){
  const el=$('kg-network');
  if(r.state!=='completed'){el.textContent=r.reason;return;}
  const positions={}, kinds=['user','movie','genre'];
  const rows=kinds.map(k=>r.nodes.filter(n=>n.kind===k));
  const height=Math.max(190,34*Math.max(...rows.map(x=>x.length))+32);
  rows.forEach((row,col)=>row.forEach((n,i)=>{
    n.color=[2,0,1][col];positions[n.id]={x:[20,240,575][col],y:(i+1)*height/(row.length+1)};
  }));
  el.innerHTML='<p class="fine">'+r.nodes.length+' 个节点 · '+r.edges.length+' 条真实关系 · 点击节点或连线查看来源</p>'+
    kgSvg(r.nodes,r.edges,positions,760,height)+'<div class="kg-inspect"></div>';
  function select(item,isNode){
    const detail=el.querySelector('.kg-inspect');
    detail.innerHTML='<strong>'+esc(item.label|| (item.relation==='rated'?'用户评分电影':'电影所属类型'))+'</strong>'+
      (item.rating!=null?'<p>评分 '+esc(item.rating)+' / 5 · '+esc(kgTime(item.timestamp))+'</p>':'')+
      '<p class="fine">'+esc(item.source)+' · '+esc(item.graph_version)+' · 截止 '+esc(kgTime(item.T1))+'</p>'+
      (isNode?'<button type="button" class="ghost">以此节点为中心展开</button>':'')+kgDetail('全部属性与来源',kgJSON(item));
    if(isNode)detail.querySelector('button').onclick=()=>{$('kg-kind').value=item.kind;$('kg-key').value=item.key;locate();};
  }
  kgClicks(el.querySelector('svg'),r.nodes,r.edges,select);
  select(r.nodes.find(n=>n.id===r.center),true);
}
async function locate(){
  const generation=++graphGeneration;
  try{
    const r=await kgTool('explore_graph',{kind:$('kg-kind').value,value:$('kg-key').value,min_rating:Number($('kg-min').value)});
    if(generation===graphGeneration)showNetwork(r);
  }catch(e){$('kg-network').textContent=e.message;}
}
const controlSpec=[
  ['rec','推荐','<label>用户 ID<input name="user_id" required type="number" min="1" value="344"></label><label>排除类型<input name="exclude_genres" value="Horror" placeholder="Horror,War"></label><label>返回数量<input name="limit" type="number" min="1" max="50" value="10" required></label>'],
  ['comm','社区','<label>社区数<input name="n_clusters" type="number" min="2" max="24" value="8" required></label><label>定位电影<input name="movie_id" type="number" min="1" placeholder="可选"></label>'],
  ['link','链接','<label>返回数量<input name="limit" type="number" min="1" max="50" value="10" required></label><label>起点类型<input name="genre" placeholder="全网 / 如 Sci-Fi"></label>']
];
$('kg-controls').innerHTML=controlSpec.map(([key,title,inputs])=>'<form class="probe" data-family="'+key+'"><label>'+title+'算法<select name="algorithm"><option value="">两种对照</option>'+kgFamilies[key].map(a=>'<option value="'+a+'">'+kgNames[a]+'</option>').join('')+'</select></label>'+inputs+'<button class="kg-action" disabled>运行'+title+'</button></form>').join('');
function pairs(obj){
  return Object.entries(obj).filter(([,v])=>v!=null).map(([k,v])=>kgPair(kgLabels[k]||k,Array.isArray(v)?v.join(', ')||'无':typeof v==='number'?kgNumber(v):v===true?'是':v)).join('');
}
function ranking(r){
  return '<ol class="kg-ranking">'+r.rows.map(m=>{
    const e=m.evidence;
    let path='';
    if(e){
      path='用户 '+e.user_id+' 给《'+esc(e.history_movie.title)+'》'+e.rating+' 分（MovieID '+e.history_movie.movie_id+'，'+esc(kgTime(e.timestamp))+'）。';
      path+=e.shared_genres?'两部电影共享 '+esc(e.shared_genres.join('、'))+' 类型。':
        '两部电影有 '+e.common_likes+' 位共同喜欢者。用户 '+e.witness_user+' 分别给出 '+e.witness_ratings.join('、')+' 分，余弦相似度 '+kgNumber(e.cosine)+'。';
      path=kgDetail('核验推荐依据','<p>'+path+'</p><p class="fine">'+esc(e.sources.join(' · '))+'</p>');
    }
    return '<li><strong>'+esc(m.title)+'</strong><div class="fine">MovieID '+m.movie_id+' · 得分 '+kgNumber(m.score)+'</div>'+path+'</li>';
  }).join('')+'</ol>';
}
function communityChart(r){
  const nodes=r.subgraph.nodes.map(n=>({...n,id:n.movie_id,key:n.movie_id,label:n.title,color:n.community-1}));
  const edges=r.subgraph.edges.map(([start,end,weight])=>({start,end,weight,relation:'共喜欢相似度 '+weight}));
  const positions={};
  nodes.forEach((n,i)=>{const a=i*2*Math.PI/nodes.length;positions[n.id]={x:215+155*Math.cos(a),y:165+138*Math.sin(a)};});
  return kgSvg(nodes,edges,positions,450,330,true);
}
function resultBlock(r,i){
  const head='<h3>'+esc(kgNames[r.algorithm]||r.algorithm)+'</h3>';
  if(r.state==='unavailable')return head+'<p class="error">'+esc(r.reason)+'</p>';
  let body='';
  if(r.communities){
    body=communityChart(r)+'<p class="fine kg-chart-info">节点颜色表示本算法的社区，点击节点或边查看证据。</p>'+
      (r.target?'<p>'+esc(r.target.title)+' 属于社区 '+r.target.community+'。</p>':'')+
      r.communities.map(c=>kgDetail('社区 '+c.community+' · '+c.size+' 部 · '+c.genres.map(x=>x[0]).join(' / '),
        '<p>内部边 '+fmt(c.internal_edges)+' 条 · 密度 '+kgNumber(c.density)+'</p><p>代表电影：'+c.representatives.map(m=>esc(m.title)+' (#'+m.movie_id+')').join('、')+'</p>')).join('');
  }else body=ranking(r);
  const metrics=r.metrics.validation?'<p class="fine">'+esc(r.evaluation_scope)+'</p>验证集<div class="meta-row">'+pairs(r.metrics.validation)+'</div>测试集<div class="meta-row">'+pairs(r.metrics.test)+'</div>':'<div class="meta-row">'+pairs(r.metrics)+'</div>';
  return head+'<p class="fine">'+esc(r.state==='partial'?r.reason:'已完成')+' · '+kgNumber(r.seconds)+' 秒 · 公共投影 '+kgNumber(r.projection_bytes/1048576)+' MiB · '+esc(r.graph_version)+'</p>'+
    (r.meaning?'<p>'+esc(r.meaning)+'</p>':'')+kgDetail('参数与评价指标','<div class="meta-row">'+pairs(r.params)+'</div>'+metrics)+body+
    '<button class="ghost kg-download" data-result="'+i+'">下载完整结果 JSON</button>';
}
function showResults(results){
  kgResults=results;
  const versions=new Set(results.filter(x=>x.graph_version).map(x=>x.graph_version));
  if(versions.size>1||(versions.size===1&&!versions.has(kgVersion))){
    $('kg-output').textContent='图谱版本已变化，请在当前版本重新运行。';return;
  }
  let info='';
  if(results.length===2 && results.every(x=>x.rows)){
    const a=new Set(results[0].rows.map(m=>m.movie_id));
    info='两份榜单共有 '+results[1].rows.filter(m=>a.has(m.movie_id)).length+' 部电影入选。';
  }else if(results.length===2 && results.every(x=>x.communities)){
    info='两种划分的加权模块度分别为 '+results.map(x=>kgNumber(x.metrics.modularity)).join(' 和 ')+'。社区编号只在各自算法内有效。';
  }
  const el=$('kg-output');
  el.innerHTML='<p>'+esc(info)+'</p><div class="kg-grid">'+results.map((r,i)=>'<article class="algo-block">'+resultBlock(r,i)+'</article>').join('')+'</div>';
  el.querySelectorAll('.kg-download').forEach(b=>b.onclick=()=>{const r=results[b.dataset.result];downloadJSON(r,r.algorithm+'_'+r.result_id+'.json');});
  el.querySelectorAll('article').forEach((block,i)=>{
    const sub=results[i].subgraph;
    if(!sub)return;
    kgClicks(block.querySelector('svg'),sub.nodes,sub.edges,(v,node)=>{block.querySelector('.kg-chart-info').textContent=node?'MovieID '+v.movie_id+' · '+v.title+' · 社区 '+v.community:'电影 '+v[0]+' ↔ '+v[1]+' · 共喜欢余弦 '+v[2];});
  });
}
async function graphChatResults(entries){
  switchView('graph');await kgStatus();
  const algorithms=[];
  for(const {tool,result} of entries){
    if(tool==='explore_graph' && kgVersion)showNetwork(result);
    if(kgNames[tool])algorithms.push(result);
  }
  if(algorithms.length)showResults(algorithms);
}
document.querySelectorAll('[data-family]').forEach(form=>form.onsubmit=async e=>{
  e.preventDefault();
  if(!kgVersion||kgBusy)return;
  kgBusy=true;graphButtons();
  const fields=new FormData(form),selected=fields.get('algorithm');
  const algos=selected?[selected]:kgFamilies[form.dataset.family];
  const args={};
  for(const [key,val] of fields){
    if(key==='algorithm'||!val.trim())continue;
    args[key]=key==='exclude_genres'?val.split(/[,，]/).map(x=>x.trim()).filter(Boolean):key==='genre'?val.trim():Number(val);
  }
  $('kg-output').textContent='运行中 · '+algos.map(a=>kgNames[a]).join(' / ');
  try{
    const results=[];
    for(const a of algos)results.push(await kgTool(a,args));
    await kgStatus();showResults(results);
  }catch(error){$('kg-output').textContent=error.message;}finally{kgBusy=false;graphButtons();}
});
$('kg-explore').onsubmit=e=>{e.preventDefault();if(kgVersion)locate();};
$('kg-build').onclick=async()=>{
  kgBusy=true;graphButtons();$('kg-status').textContent='正在校验来源、构建图谱并登记评价…';
  try{const r=await kgTool('build_graph');await kgStatus();if(r.state!=='ready')$('kg-status').textContent=r.reason;}
  catch(e){$('kg-status').textContent=e.message;}finally{kgBusy=false;graphButtons();}
};
$('tab-graph').onclick=()=>{switchView('graph');kgStatus();};
switchView('graph');
kgStatus().then(()=>{if(kgVersion)locate();});
