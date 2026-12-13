import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import {runInNewContext} from 'node:vm';

const source=readFileSync(new URL('../particles.mjs',import.meta.url),'utf8');
const html=readFileSync(new URL('../index.html',import.meta.url),'utf8');

function field(initialReduce=false){
 const toggle=new EventTarget(), reduce=new EventTarget(), document=new EventTarget();
 const frames=new Map(), attributes=new Map();
 let id=0;
 document.hidden=false;
 reduce.matches=initialReduce;
 toggle.setAttribute=(key,value)=>attributes.set(key,value);
 const ctx=new Proxy({}, {get:()=>()=>{}});
 const canvas={getContext:()=>ctx,getBoundingClientRect:()=>({width:320,height:200})};
 const window={addEventListener(){},matchMedia:()=>reduce};
 const setup=runInNewContext(source.replace('export function','function')+'\nparticleField',{
  window,document,matchMedia:window.matchMedia,devicePixelRatio:1,
  requestAnimationFrame:callback=>{frames.set(++id,callback);return id;},
  cancelAnimationFrame:next=>frames.delete(next)
 });
 setup(canvas,toggle);
 return {toggle,frames,attributes,click:()=>toggle.dispatchEvent(new Event('click')),
  setReduce(value){reduce.matches=value;reduce.dispatchEvent(new Event('change'));},
  setHidden(value){document.hidden=value;document.dispatchEvent(new Event('visibilitychange'));}
 };
}

test('new system Reduce Motion stops particles even after a manual pause and resume',()=>{
 const f=field();
 assert.equal(f.frames.size,1);
 f.click();
 assert.equal(f.frames.size,0);
 f.click();
 assert.equal(f.frames.size,1);
 f.setReduce(true);
 assert.equal(f.frames.size,0);
 assert.equal(f.toggle.textContent,'开启动效');
 f.setReduce(false);
 assert.equal(f.frames.size,0);
 f.click();
 assert.equal(f.frames.size,1);
 f.setHidden(true);
 assert.equal(f.frames.size,0);
 f.setHidden(false);
 assert.equal(f.frames.size,1);
});

test('initial Reduce Motion is honored and the command name comes from visible text',()=>{
 const f=field(true);
 assert.equal(f.frames.size,0);
 assert.equal(f.toggle.textContent,'开启动效');
 assert.equal(f.attributes.has('aria-label'),false);
 assert.equal(f.attributes.has('aria-pressed'),false);
 assert.doesNotMatch(html.match(/<button[^>]*id="motion"[^>]*>/)[0],/aria-(?:label|pressed)/);
});
