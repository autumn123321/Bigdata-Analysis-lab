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
let kgVersion = '', kgBusy = false, graphGeneration = 0;
let locating = false, graphVisit = null, activeMode = 'rec', runningMode = null;
const graphTrail = [];
const resultsByMode = new Map();
const modeNames = {rec:'电影推荐',comm:'社区发现',link:'链接排名'};
const entityNames = {user:'用户',movie:'电影',genre:'类型'};
const networkEmpty = '<p class="workspace-empty">选择实体后点击「定位节点」。</p>';
const resultsEmpty = '<p class="workspace-empty">执行当前任务后，结果和证据会显示在这里。</p>';
const kgJSON = x => '<pre>'+esc(JSON.stringify(x,null,2))+'</pre>';
const kgDetail = (label,html) => '<details><summary>'+esc(label)+'</summary>'+html+'</details>';
const kgTool = (tool,args={}) => api('/api/graph/tool',{tool,args});
const kgTime = ts => new Date(ts*1000).toISOString().replace('T',' ').replace('.000Z',' UTC');
const kgNumber = n => Number(n).toLocaleString('zh-CN',{maximumSignificantDigits:6});
const kgPair = (label,value) => chip(label,esc(value));
function graphButtons(){
  $('kg-find').disabled=!kgVersion||kgBusy||locating;
  $('kg-find').textContent=locating?'定位中…':'定位节点';
  $('kg-back').disabled=!graphTrail.length||!kgVersion||kgBusy||locating;
  $('kg-controls').querySelectorAll('.kg-action').forEach(b=>b.disabled=!kgVersion||kgBusy||Boolean(runningMode));
  $('kg-build').disabled=kgBusy||locating||Boolean(runningMode);
}
async function kgStatus(){
  let r;
  try { r=await api('/api/graph/status'); } catch(e) {r={reason:e.message};}
  const previous=kgVersion;
  kgVersion=r.state==='ready'?r.graph_version:'';
  if(previous!==kgVersion){
    graphGeneration++;
    graphTrail.length=0;
    graphVisit=null;
    locating=false;
    resultsByMode.clear();
    $('kg-network').innerHTML=kgVersion?networkEmpty:'<p class="workspace-empty">等待图谱校验。</p>';
    $('kg-find-status').textContent='';
    renderMode();
  }
  graphButtons();
  if(!kgVersion){$('kg-status').innerHTML='<p class="error">'+esc(r.reason)+'</p>';return;}
  const c=r.coverage, e=r.entities, rel=r.relations, v=r.validation;
  const expanded=$('kg-status').querySelector('details')?.open;
  const metrics=[['训练用户',e.users],['训练电影',e.movies],['训练评分',rel.rated],['电影类型',e.genres]];
  $('kg-status').innerHTML='<dl class="kg-stats">'+metrics.map(([key,value])=>'<div><dt>'+key+'</dt><dd>'+fmt(value)+'</dd></div>').join('')+
    '</dl><div class="kg-status-line"><span class="kg-ready">校验通过</span><code>'+esc(kgVersion)+'</code><span>训练截止 '+esc(kgTime(r.T1).slice(0,10))+' UTC</span></div>'+
    kgDetail('版本、覆盖与校验证据',
      '<p>清洗 '+esc(r.clean_version)+' · 分析 '+esc(r.analysis_version)+'</p>'+
      '<p>覆盖 '+fmt(e.users)+' / '+fmt(c.clean_users)+' 位用户、'+fmt(e.movies)+' / '+fmt(c.clean_movies)+' 部电影。已关联 '+fmt(c.profiles)+' 份画像和 '+fmt(rel.has_genre)+' 条类型边。</p>'+
      '<p>投影含 '+fmt(c.connected_movies)+' 部有连接的电影、'+fmt(r.projection.edges)+' 条无向边。验证期 '+fmt(c.validation_ratings)+' 条、测试期 '+fmt(c.test_ratings)+' 条评分仅用于离线评价。验证截止 '+esc(kgTime(r.T2))+'。</p>'+
      '<p>重复训练评分 '+v.duplicate_training_events+' 条，悬空端点 '+v.dangling_endpoints+' 个。最近一条训练评分为 '+esc(kgTime(v.max_train_timestamp))+'。</p>'+kgJSON(r));
  if(expanded)$('kg-status').querySelector('details').open=true;
}
function kgSvg(nodes,edges,positions,w,h,small=false){
  const colors=['#157468','#a26816','#405ab7','#8963a0','#397f88','#a44d54','#607b3d','#92694b'];
  const lines=edges.map((e,i)=>{
    const a=positions[e.start],b=positions[e.end];
    const relation=e.relation==='rated'?'评分 '+e.rating+' 分':e.relation==='has_genre'?'类型关系':e.relation;
    return '<g class="kg-edge" tabindex="0" role="button" data-edge="'+i+'"><title>'+esc(relation)+'</title><line x1="'+a.x+'" y1="'+a.y+'" x2="'+b.x+'" y2="'+b.y+'"/><line class="hit" x1="'+a.x+'" y1="'+a.y+'" x2="'+b.x+'" y2="'+b.y+'"/></g>';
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
    el.querySelector('.is-selected')?.classList.remove('is-selected');
    target.classList.add('is-selected');
    handle(isNode?nodes[Number(target.dataset.node)]:edges[Number(target.dataset.edge)],isNode);
  }
  el.onclick=activate;
  el.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();activate(e);}};
}
function showNetwork(r){
  const el=$('kg-network');
  const positions={}, kinds=Object.keys(entityNames);
  const rows=kinds.map(k=>r.nodes.filter(n=>n.kind===k));
  const height=Math.max(170,25*Math.max(...rows.map(x=>x.length))+40);
  const columns=[24,246,556];
  rows.forEach((row,col)=>row.forEach((n,i)=>{
    n.color=[2,0,1][col];
    positions[n.id]={x:columns[col],y:(i+1)*height/(row.length+1)};
  }));
  el.innerHTML='<div class="kg-legend"><div><span data-kind="user">用户</span><span data-kind="movie">电影</span><span data-kind="genre">类型</span></div>'+
    '<span>'+r.nodes.length+' 个节点 / '+r.edges.length+' 条关系</span></div>'+
    '<div class="kg-network-body"><div class="kg-canvas" tabindex="0" aria-label="图谱画布，可横向滚动">'+
    kgSvg(r.nodes,r.edges,positions,680,height)+'</div><section class="kg-inspect" aria-label="所选图谱元素" aria-live="polite"></section></div>';
  const chart=el.querySelector('svg');
  const detail=el.querySelector('.kg-inspect');
  const labels=new Map(r.nodes.map(n=>[n.id,n.label]));
  const status=$('kg-find-status');
  function setTarget(node){
    fillGraphQuery({kind:node.kind,value:String(node.key),min_rating:Number($('kg-min').value)});
  }
  function select(item,isNode,fromActivation=true){
    if(isNode&&fromActivation){
      setTarget(item);
      status.classList.remove('inline-error','inline-success');
      status.textContent='已选中 · '+item.label+'。点击「定位节点」展开。';
    }
    const heading=isNode?item.label:item.relation==='rated'?'评分关系':'类型关系';
    const context=isNode?entityNames[item.kind]:labels.get(item.start)+' → '+labels.get(item.end);
    const facets=isNode&&item.genres?.length?'<p class="kg-context">'+esc(item.genres.join(' · '))+'</p>':'';
    detail.innerHTML='<p class="kg-context">'+esc(context)+'</p><h3>'+esc(heading)+'</h3>'+facets+
      (item.rating!=null?'<p class="kg-rating">'+esc(item.rating)+' <span>/ 5 分</span></p><p class="fine">'+esc(kgTime(item.timestamp))+'</p>':'')+
      '<p class="kg-source">来源 <code>'+esc(item.source)+'</code></p>'+
      (isNode&&item.id!==r.center?'<button type="button" class="ghost">以此节点为中心展开 →</button>':'')+
      kgDetail('全部属性与来源',kgJSON(item));
    const expand=detail.querySelector('button');
    if(expand)expand.onclick=()=>{
      setTarget(item);
      $('kg-explore').requestSubmit();
    };
  }
  kgClicks(chart,r.nodes,r.edges,select);
  const center=r.nodes.findIndex(n=>n.id===r.center);
  const node=r.nodes[center];
  const marker=chart.querySelector('[data-node="'+center+'"]');
  marker.classList.add('is-center','is-selected');
  select(node,true,false);

  status.classList.remove('inline-error');
  status.classList.add('inline-success');
  status.textContent='已定位 · '+node.label+(r.edges.length?'':'（当前筛选下没有关系）');
  const canvas=el.querySelector('.kg-canvas');
  const point=marker.querySelector('circle').getBoundingClientRect();
  const bounds=canvas.getBoundingClientRect();
  canvas.scrollLeft+=point.left+point.width/2-bounds.left-canvas.clientWidth/2;
  canvas.scrollTop+=point.top+point.height/2-bounds.top-canvas.clientHeight/2;
}
const genreChoices=['Action','Adventure','Animation',"Children's",'Comedy','Crime','Documentary','Drama','Fantasy','Film-Noir','Horror','Musical','Mystery','Romance','Sci-Fi','Thriller','War','Western'];
function setGraphKind(){
  const kind=$('kg-kind').value, field=$('kg-key');
  $('kg-key-label').textContent=kind==='genre'?'电影类型':entityNames[kind]+' ID';
  $('kg-min-label').hidden=kind==='genre';
  field.inputMode=kind==='genre'?'text':'numeric';
  field.placeholder={user:'例如 344',movie:'例如 2571',genre:'例如 Sci-Fi'}[kind];
  if(kind==='genre')field.setAttribute('list','kg-genres');
  else field.removeAttribute('list');
}
function fillGraphQuery(query){
  $('kg-kind').value=query.kind;
  $('kg-key').value=query.value;
  $('kg-key').removeAttribute('aria-invalid');
  $('kg-min').value=String(query.min_rating);
  setGraphKind();
}
async function locate(query,back=false){
  if(!kgVersion||locating||kgBusy)return;
  const generation=++graphGeneration;
  const status=$('kg-find-status');
  status.classList.remove('inline-error','inline-success');
  status.textContent='正在读取邻居…';
  locating=true;
  graphButtons();
  try{
    const r=await kgTool('explore_graph',query);
    if(generation!==graphGeneration)return;
    if(r.state!=='completed')throw Error(r.reason);
    if(back)graphTrail.pop();
    else if(graphVisit&&JSON.stringify(graphVisit)!==JSON.stringify(query)){
      graphTrail.push(graphVisit);
      if(graphTrail.length>30)graphTrail.shift();
    }
    graphVisit=query;
    showNetwork(r);
  }catch(e){
    if(generation===graphGeneration){
      status.textContent='定位失败 · '+e.message+(graphVisit?'。下方保留上次成功结果。':'');
      status.classList.add('inline-error');
    }
  }finally{
    if(generation===graphGeneration){locating=false;graphButtons();}
  }
}
const controlSpec=[
  ['rec','运行推荐','<label>用户 ID<input name="user_id" required type="number" min="1" value="344"></label><label>排除类型<input name="exclude_genres" list="kg-genres" value="Horror" placeholder="例如 Horror,War"></label><label>返回数量<input name="limit" type="number" min="1" max="50" value="10" required></label>'],
  ['comm','运行社区分析','<label>社区数<input name="n_clusters" type="number" min="2" max="24" value="8" required></label><label>定位电影<input name="movie_id" type="number" min="1" placeholder="可选"></label>'],
  ['link','运行链接排名','<label>返回数量<input name="limit" type="number" min="1" max="50" value="10" required></label><label>起点类型<input name="genre" list="kg-genres" placeholder="全网 / 如 Sci-Fi"></label>']
];
$('kg-modes').innerHTML=Object.entries(modeNames).map(([key,name])=>'<button type="button" data-mode="'+key+'" aria-pressed="'+(key===activeMode)+'">'+name+'</button>').join('');
$('kg-controls').innerHTML='<datalist id="kg-genres">'+genreChoices.map(g=>'<option value="'+esc(g)+'"></option>').join('')+'</datalist>'+
  controlSpec.map(([key,runLabel,inputs])=>'<form class="probe" data-family="'+key+'" '+(key===activeMode?'':'hidden')+'>'+
    '<label>算法<select name="algorithm"><option value="">两种算法对照</option>'+kgFamilies[key].map(a=>'<option value="'+a+'">'+kgNames[a]+'</option>').join('')+'</select></label>'+
    inputs+'<button class="kg-action" disabled>'+runLabel+'</button></form>').join('');
function pairs(obj){
  return Object.entries(obj).filter(([,v])=>v!=null).map(([k,v])=>kgPair(kgLabels[k]||k,Array.isArray(v)?v.join(', ')||'无':typeof v==='number'?kgNumber(v):v===true?'是':v)).join('');
}
function ranking(r){
  if(!r.rows.length)return '<p class="workspace-empty">当前条件下暂无结果。</p>';
  return '<ol class="kg-ranking">'+r.rows.map((m,index)=>{
    const e=m.evidence;
    let path='';
    if(e){
      path='用户 '+e.user_id+' 给《'+esc(e.history_movie.title)+'》'+e.rating+' 分（MovieID '+e.history_movie.movie_id+'，'+esc(kgTime(e.timestamp))+'）。';
      path+=e.shared_genres?'两部电影共享 '+esc(e.shared_genres.join('、'))+' 类型。':
        '两部电影有 '+e.common_likes+' 位共同喜欢者。用户 '+e.witness_user+' 分别给出 '+e.witness_ratings.join('、')+' 分，余弦相似度 '+kgNumber(e.cosine)+'。';
      path=kgDetail('核验推荐依据','<p>'+path+'</p><p class="fine">'+esc(e.sources.join(' · '))+'</p>');
    }
    return '<li><span class="kg-rank" aria-label="排名 '+(index+1)+'">'+(index+1)+'</span><div class="kg-ranked-film"><strong>'+esc(m.title)+'</strong><p class="fine">MovieID '+m.movie_id+'</p>'+path+'</div><span class="kg-score">'+kgNumber(m.score)+'</span></li>';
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
  el.innerHTML=(info?'<p class="kg-comparison">'+esc(info)+'</p>':'')+'<div class="kg-grid">'+results.map((r,i)=>'<article class="algo-block">'+resultBlock(r,i)+'</article>').join('')+'</div>';
  el.querySelectorAll('.kg-download').forEach(b=>b.onclick=()=>{const r=results[b.dataset.result];downloadJSON(r,r.algorithm+'_'+r.result_id+'.json');});
  el.querySelectorAll('article').forEach((block,i)=>{
    const sub=results[i].subgraph;
    if(!sub)return;
    kgClicks(block.querySelector('svg'),sub.nodes,sub.edges,(v,node)=>{block.querySelector('.kg-chart-info').textContent=node?'MovieID '+v.movie_id+' · '+v.title+' · 社区 '+v.community:'电影 '+v[0]+' ↔ '+v[1]+' · 共喜欢余弦 '+v[2];});
  });
}
function renderMode(){
  const status=$('kg-run-status');
  status.textContent=runningMode===activeMode?'正在运行'+modeNames[activeMode]+'…':'';
  status.classList.remove('inline-error');
  const output=$('kg-output');
  output.setAttribute('aria-busy',String(runningMode===activeMode));
  if(!kgVersion){output.innerHTML='<p class="workspace-empty">图谱校验通过后可运行算法。</p>';return}
  const results=resultsByMode.get(activeMode);
  if(results)showResults(results);
  else output.innerHTML=runningMode===activeMode?'':resultsEmpty;
}
function activateMode(mode){
  activeMode=mode;
  $('kg-modes').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.mode===mode)));
  $('kg-controls').querySelectorAll('form').forEach(form=>form.hidden=form.dataset.family!==mode);
  renderMode();
}
$('kg-modes').addEventListener('click',e=>{
  const button=e.target.closest('[data-mode]');
  if(button&&button.dataset.mode!==activeMode)activateMode(button.dataset.mode);
});
async function graphChatResults(entries){
  switchView('graph');await kgStatus();
  const grouped=new Map();
  for(const {tool,result} of entries){
    if(tool==='explore_graph'&&result.state==='completed'&&result.graph_version===kgVersion){
      const node=result.nodes.find(n=>n.id===result.center);
      const query={kind:node.kind,value:String(node.key),min_rating:result.min_rating};
      if(graphVisit&&JSON.stringify(graphVisit)!==JSON.stringify(query))graphTrail.push(graphVisit);
      graphVisit=query;
      fillGraphQuery(query);
      showNetwork(result);
      graphButtons();
    }
    const mode=Object.keys(kgFamilies).find(key=>kgFamilies[key].includes(tool));
    if(mode){
      if(!grouped.has(mode))grouped.set(mode,[]);
      grouped.get(mode).push(result);
    }
  }
  for(const [mode,results] of grouped)resultsByMode.set(mode,results);
  if(grouped.size){
    activateMode(grouped.keys().next().value);
    $('agent-results').hidden=false;
  }
}
$('kg-controls').querySelectorAll('form').forEach(form=>form.onsubmit=async e=>{
  e.preventDefault();
  if(!kgVersion||kgBusy||runningMode)return;
  const mode=form.dataset.family;
  runningMode=mode;
  graphButtons();
  const fields=new FormData(form),selected=fields.get('algorithm');
  const algos=selected?[selected]:kgFamilies[mode];
  const args={};
  for(const [key,val] of fields){
    if(key==='algorithm'||!val.trim())continue;
    args[key]=key==='exclude_genres'?val.split(/[,，]/).map(x=>x.trim()).filter(Boolean):key==='genre'?val.trim():Number(val);
  }
  const status=$('kg-run-status');
  renderMode();
  let message='',failed=false;
  try{
    const results=[];
    for(const a of algos)results.push(await kgTool(a,args));
    await kgStatus();
    resultsByMode.set(mode,results);
    message=results.every(r=>r.state==='unavailable')?'当前条件下未能生成结果。':'查询结束，结果已更新。';
  }catch(error){message=error.message;failed=true;}
  finally{
    runningMode=null;
    graphButtons();
    if(activeMode===mode){
      renderMode();
      status.textContent=message;
      status.classList.toggle('inline-error',failed);
    }
  }
});
$('kg-kind').onchange=()=>{
  $('kg-key').value='';
  $('kg-key').removeAttribute('aria-invalid');
  setGraphKind();
  $('kg-key').focus();
};
$('kg-key').oninput=()=>$('kg-key').removeAttribute('aria-invalid');
$('kg-explore').onsubmit=e=>{
  e.preventDefault();
  const kind=$('kg-kind').value,value=$('kg-key').value.trim();
  if(!value||(kind!=='genre'&&(!/^[0-9]+$/.test(value)||!Number.isSafeInteger(Number(value))||Number(value)<1))){
    const status=$('kg-find-status');
    status.textContent=kind==='genre'?'请输入英文电影类型，例如 Sci-Fi。':'请输入正整数 ID，例如 '+(kind==='user'?'344。':'2571。');
    status.classList.remove('inline-success');
    status.classList.add('inline-error');
    $('kg-key').setAttribute('aria-invalid','true');
    $('kg-key').focus();
    return;
  }
  $('kg-key').removeAttribute('aria-invalid');
  locate({kind,value,min_rating:kind==='genre'?1:Number($('kg-min').value)});
};
$('kg-back').onclick=()=>{
  const previous=graphTrail.at(-1);
  if(previous){fillGraphQuery(previous);locate(previous,true);}
};
$('kg-build').onclick=async()=>{
  kgBusy=true;graphButtons();$('kg-status').textContent='正在校验来源、构建图谱并登记评价…';
  try{const r=await kgTool('build_graph');await kgStatus();if(r.state!=='ready')$('kg-status').textContent=r.reason;}
  catch(e){$('kg-status').textContent=e.message;}finally{kgBusy=false;graphButtons();}
  if(kgVersion&&!graphVisit)$('kg-explore').requestSubmit();
};
$('tab-graph').onclick=async()=>{
  switchView('graph');
  await kgStatus();
  if(kgVersion&&!graphVisit&&!locating)$('kg-explore').requestSubmit();
};
switchView('graph');
setGraphKind();
kgStatus().then(()=>{if(kgVersion)$('kg-explore').requestSubmit();});
