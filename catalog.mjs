export const repo = 'https://github.com/zeqianlu22-source/skill-atlas';
const norm = value => String(value ?? '').normalize('NFKC').toLocaleLowerCase();
export function filter(items, {query='',category='',platform=''} = {}) {
  const text=norm(query).trim();
  function match(text, selectedPlatform) {
    const terms=text.split(/\s+/).filter(Boolean);
    return items.filter(item => {
      if(category && category!==item.category) return false;
      if(selectedPlatform && !item.platforms.includes(selectedPlatform)) return false;
      const words=norm([item.name,item.publisher,item.summary,item.license,...item.tags,...item.platforms].join(' '));
      return terms.every(term => words.includes(term));
    });
  }
  const direct=match(text,platform);
  if(direct.length) return direct;
  // Recognize a platform in a Chinese task phrase without changing the selected filters.
  const phrase=text.match(/^用\s*(codex|claude\s*code)\s*([\p{Script=Han}].*)$/u);
  if(!phrase) return direct;
  const requestedPlatform=phrase[1]==='codex'?'Codex':'Claude Code';
  if(platform && platform!==requestedPlatform) return direct;
  return match(phrase[2],requestedPlatform);
}
export function sort(items, order='featured') {
  const name=(a,b)=>a.name.localeCompare(b.name,'en');
  return [...items].sort(order==='name'?name:order==='recent'?(a,b)=>(b.checked??'').localeCompare(a.checked??'')||name(a,b):(a,b)=>Number(!!b.featured)-Number(!!a.featured)||name(a,b));
}
export function pageFor(items, requested=1, size=9) {
  const pages=Math.max(1,Math.ceil(items.length/size)), page=Math.max(1,Math.min(pages,Math.trunc(requested)||1));
  return {items:items.slice((page-1)*size,page*size),page,pages};
}
export function issueUrl(kind,title='') {
  const templates=new Map([['correction',['correction.yml','[纠错]']],['submission',['submission.yml','[推荐]']],['feedback',['feedback.yml','[反馈]']]]);
  if(!templates.has(kind)) throw new TypeError('Unknown feedback type');
  const [template,prefix]=templates.get(kind), u=new URL(repo+'/issues/new');
  u.searchParams.set('template',template);
  if(title){
    const subject=title.slice(0,120);
    u.searchParams.set('title',prefix+' '+subject);
    if(kind==='correction')u.searchParams.set('entry',subject);
  }
  return u.href;
}

export function bindCommittedSearch(input, currentQuery, applyQuery) {
  let composing=false;
  const commit=()=>{
    const value=input.value;
    if(value!==currentQuery()) applyQuery(value);
  };
  input.addEventListener('compositionstart',()=>{composing=true;});
  input.addEventListener('compositionend',()=>{composing=false;commit();});
  input.addEventListener('input',event=>{if(!composing&&!event.isComposing)commit();});
}
