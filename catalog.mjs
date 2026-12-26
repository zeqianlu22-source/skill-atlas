export const repo = 'https://github.com/zeqianlu22-source/skill-atlas';
const copilotPlatform='GitHub Copilot CLI';
const copilotTerms=new Set(['github','copilot','cli']);
// Chinese typists often omit the space beside Latin words: read Excel公式 as Excel 公式.
const spaceLatin = text => text.replace(/\p{Script=Han}(?=[a-z0-9])|[a-z0-9](?=\p{Script=Han})/gu,'$& ');
const norm = value => String(value ?? '').normalize('NFKC').toLocaleLowerCase();
export function filter(items, {query='',category='',platform=''} = {}) {
  const text=norm(query).trim();
  function match(text, selectedPlatform) {
    const terms=text.split(/\s+/).filter(Boolean);
    return items.filter(item => {
      if(category && category!==item.category) return false;
      if(selectedPlatform && !item.platforms.includes(selectedPlatform)) return false;
      // Platform words are exact so that, for example, Git isn't a match for GitHub.
      const otherPlatforms=item.platforms.filter(name=>name!==copilotPlatform);
      const hasCopilot=item.platforms.includes(copilotPlatform);
      const words=norm([item.name,item.publisher,item.summary,item.license,...item.tags,...otherPlatforms].join(' '));
      return terms.every(term => words.includes(term) || (hasCopilot && copilotTerms.has(term)));
    });
  }
  // An explicit Copilot task must respect the user's selected platform before literal matching.
  const copilot=text.match(/^用\s*(?:github\s*)?copilot(?:\s*cli)?\s*([\p{Script=Han}].*)$/u);
  if(copilot) return platform && platform!==copilotPlatform ? [] : match(spaceLatin(copilot[1]),copilotPlatform);
  const direct=match(text,platform);
  if(direct.length) return direct;
  // Recognize a platform in a Chinese task phrase without changing the selected filters.
  const phrase=text.match(/^用\s*(codex|claude\s*code)\s*([\p{Script=Han}].*)$/u);
  if(!phrase) return match(spaceLatin(text),platform);
  const requestedPlatform=phrase[1]==='codex'?'Codex':'Claude Code';
  if(platform && platform!==requestedPlatform) return direct;
  return match(spaceLatin(phrase[2]),requestedPlatform);
}
export function canRecoverByClearingPlatform(items, state) {
  return Boolean(state.platform && filter(items,state).length===0 && filter(items,{...state,platform:''}).length);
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
