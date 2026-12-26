import { skills } from './data.mjs';
import {filter,sort,issueUrl,pageFor,bindCommittedSearch,canRecoverByClearingPlatform} from './catalog.mjs';
import {particleField} from './particles.mjs';
const $=id=>document.getElementById(id);
const make=(tag,cls='',value='')=>{const n=document.createElement(tag);if(cls)n.className=cls;if(value)n.textContent=value;return n;};
const link=(value,url,cls='')=>{const n=make('a',cls,value);n.href=url;n.rel='noopener noreferrer';return n;};
const cats={dev:['开发与测试','⌘'],design:['设计与创作','◇'],writing:['写作与工作流','≋'],research:['研究与数据','⊙']};
const platforms=[...new Set(skills.flatMap(x=>x.platforms))].sort();
const params=new URL(location.href).searchParams;
const state={query:(params.get('q')??'').slice(0,160),category:Object.hasOwn(cats,params.get('category'))?params.get('category'):'',platform:platforms.includes(params.get('platform'))?params.get('platform'):'',order:['name','recent'].includes(params.get('order'))?params.get('order'):'featured',page:Number(params.get('page'))||1};
$('metric-skills').textContent=skills.length;
$('metric-publishers').textContent=new Set(skills.map(x=>x.publisher)).size;
for(const platform of platforms){const o=make('option','',platform);o.value=platform;$('platform').append(o);}
$('query').value=state.query;$('query').maxLength=160;$('platform').value=state.platform;$('order').value=state.order;
for(const [k,name] of [['','全部'],...Object.entries(cats).map(([k,v])=>[k,v[0]])]){
 const b=make('button','chip',name);b.type='button';b.dataset.category=k;
 b.addEventListener('click',()=>{state.category=k;state.page=1;render();});
 $('categories').append(b);
}
for(const key of ['correction','submission','feedback']) $('feedback-'+key).href=issueUrl(key);
const dialog=$('detail');
function openDetail(item){
 const area=$('detail-content'), text=make('p','',item.summary), meta=make('p','detail-meta',item.publisher+' · '+cats[item.category][0]+' · '+item.license);
 $('detail-title').textContent=item.name;
 const dl=make('dl'); for(const [label,value] of [['支持或适用格式',item.platforms.join(' / ')],['使用前先看',item.caution],['核对日期',item.checked]])dl.append(make('dt','',label),make('dd','',value));
 const actions=make('div','detail-actions');actions.append(link('查看上游说明',item.source,'btn primary'),link('查看许可证',item.licenseUrl,'btn ghost'),link('在 GitHub 公开纠错',issueUrl('correction',item.name),'text-link'));
 const share=make('button','text-link','复制此技能链接');share.type='button';actions.append(share);
 const status=make('div','detail-share-status');status.setAttribute('role','status');
 const manual=make('input','detail-share-url');manual.type='text';manual.readOnly=true;manual.hidden=true;manual.setAttribute('aria-label','此技能的链接');
 share.addEventListener('click',async()=>{
  const url=new URL(location.href);url.search='';url.searchParams.set('skill',item.id);url.hash='directory';
  status.textContent='';
  try{
   await navigator.clipboard.writeText(url.href);
   manual.hidden=true;status.textContent='已复制技能链接';
  }catch{
   if(!dialog.open||!area.contains(manual))return;
   manual.value=url.href;manual.hidden=false;manual.focus();manual.select();
   status.textContent='无法自动复制，请手动复制链接。';
  }
 });
 area.replaceChildren(meta,text,dl,actions,status,manual);dialog.showModal();area.scrollTop=0;
}
dialog.addEventListener('click',e=>{if(e.target===dialog)dialog.close();});
function card(x){
 const a=make('article','card'),top=make('div','card-top'),icon=make('span','category-icon',cats[x.category][1]), license=make('span','license',x.license);
 icon.setAttribute('aria-hidden','true');top.append(icon,license);
 const label=make('div');label.append(make('h3','',x.name),make('div','publisher',x.publisher+' · '+cats[x.category][0]));
 const bottom=make('div','card-bottom');
 const d=make('button','details','查看详情');d.type='button';d.setAttribute('aria-label','查看 '+x.name+' 的详情');d.addEventListener('click',()=>openDetail(x));
 bottom.append(make('span','tag',x.platforms.join(' · ')),d);a.append(top,label,make('p','',x.summary),bottom);return a;
}
$('filters').addEventListener('submit',e=>e.preventDefault());
bindCommittedSearch($('query'),()=>state.query,query=>{state.query=query;state.page=1;render();});
$('platform').addEventListener('change',e=>{state.platform=e.target.value;state.page=1;render();});
$('order').addEventListener('change',e=>{state.order=e.target.value;state.page=1;render();});
$('clear').addEventListener('click',()=>{Object.assign(state,{query:'',category:'',platform:'',order:'featured',page:1});$('query').value='';$('platform').value='';$('order').value='featured';render();$('query').focus();});
function render(){
 const found=sort(filter(skills,state),state.order), {items,page,pages}=pageFor(found,state.page);
 state.page=page;for(const c of $('categories').children)c.setAttribute('aria-pressed',String(c.dataset.category===state.category));
 $('clear').hidden=!(state.query||state.category||state.platform||state.order!=='featured');
 $('result-count').textContent=found.length?'找到 '+found.length+' 项技能'+(pages>1?' · 第 '+page+' / '+pages+' 页':''):'没有匹配的技能';
 if(items.length) $('results').replaceChildren(...items.map(card));
 else {
  const empty=make('div','empty');
  const recover=canRecoverByClearingPlatform(skills,state);
  empty.append(make('p','',recover?'换成全部平台即可看到匹配的技能。':'试试更短的关键词，或者取消一个筛选条件。'));
  if(recover){
   const clearPlatform=make('button','plain','取消平台筛选');clearPlatform.type='button';
   clearPlatform.addEventListener('click',()=>{
    state.platform='';state.page=1;$('platform').value='';render();$('platform').focus();
   });
   empty.append(clearPlatform);
  }
  $('results').replaceChildren(empty);
 }
 const paging=$('paging');paging.replaceChildren();
 if(pages>1){
  const add=(target,value,disabled=false)=>{
   const b=make('button','',value);b.type='button';b.disabled=disabled;
   if(value===String(page))b.setAttribute('aria-current','page');
   b.addEventListener('click',()=>{state.page=target;render();$('directory-title').setAttribute('tabindex','-1');$('directory-title').focus({preventScroll:true});$('directory').scrollIntoView();});paging.append(b);
  };
  add(page-1,'上一页',page===1);
  for(let i=1;i<=pages;i++)add(i,String(i));
  add(page+1,'下一页',page===pages);
 }
 const url=new URL(location.href);
 for(const [key,value] of [['q',state.query],['category',state.category],['platform',state.platform],['order',state.order==='featured'?'':state.order],['page',page===1?'':page]]){
  if(value)url.searchParams.set(key,value);else url.searchParams.delete(key);
 }
 if(url.href!==location.href) history.replaceState(null,'',url);
}
render();
if(params.has('skill')){
 const item=skills.find(skill=>skill.id===params.get('skill'));
 const clearDetailLink=()=>{
  const url=new URL(location.href);url.searchParams.delete('skill');history.replaceState(null,'',url);
 };
 if(item){
  const heading=$('directory-title');heading.setAttribute('tabindex','-1');heading.focus({preventScroll:true});
  dialog.addEventListener('close',clearDetailLink,{once:true});
  openDetail(item);
  // Initial fragment scrolling may clear the modal's focus before load.
  // Repair it only if the original detail is still open and focus is outside.
  window.addEventListener('load',()=>requestAnimationFrame(()=>{
   if(dialog.open&&new URL(location.href).searchParams.get('skill')===item.id&&!dialog.contains(document.activeElement)){
    dialog.querySelector('.close').focus({preventScroll:true});
   }
  }),{once:true});
 }else clearDetailLink();
}
particleField($('particles'),$('motion'));
