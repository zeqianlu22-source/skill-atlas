import test from 'node:test';
import assert from 'node:assert/strict';
import { filter, sort, issueUrl, pageFor, bindCommittedSearch } from '../catalog.mjs';
import { skills } from '../data.mjs';
const sample = [
 {name:'UI Craft',summary:'网页设计',category:'design',platforms:['Codex'],publisher:'Example',tags:['React'], featured:true},
 {name:'API Test',summary:'接口测试',category:'dev',platforms:['Claude Code'],publisher:'Example',tags:['React']},
 {name:'Other UI',summary:'网页设计',category:'dev',platforms:['Codex'],publisher:'Example',tags:[]}
];
test('Chinese keywords and normalized Latin terms combine across fields',()=>assert.deepEqual(filter(sample,{query:'网页　ＲＥＡＣＴ'}).map(x=>x.name),['UI Craft']));
test('platform and category intersect with search',()=>assert.deepEqual(filter(sample,{query:'UI',category:'dev',platform:'Codex'}).map(x=>x.name),['Other UI']));
test('missing query returns no results without throwing',()=>assert.deepEqual(filter(sample,{query:'无匹配'}),[]));
test('sort does not mutate data',()=>{ assert.equal(sort(sample,'name')[0].name,'API Test'); assert.equal(sample[0].name,'UI Craft'); });
test('pagination clamps out-of-range current page',()=>assert.deepEqual(pageFor(sample,11,2),{items:[sample[2]],page:2,pages:2}));
test('empty result stays on page one',()=>assert.deepEqual(pageFor([],9,2),{items:[],page:1,pages:1}));
test('feedback uses the approved repository and an allowlisted issue template',()=>{const u=new URL(issueUrl('correction','UI & Docs')); assert.equal(u.origin,'https://github.com');assert.equal(u.pathname,'/zeqianlu22-source/skill-atlas/issues/new');assert.equal(u.searchParams.get('template'),'correction.yml');assert.equal(u.searchParams.get('title'),'[纠错] UI & Docs');assert.throws(()=>issueUrl('bad'));});
test('catalogue has 24+ distinct verified upstream paths with no external script install',()=>{assert.ok(skills.length>=24);assert.equal(new Set(skills.map(s=>s.id)).size,skills.length); for(const s of skills){assert.match(s.source,/^https:\/\/github\.com\/[^/]+\/[^/]+\/blob\/[0-9a-f]{40}\/(?:[^/]+\/)*SKILL\.md$/);assert.match(s.license,/^(MIT|Apache-2.0|BSD-3-Clause)$/);assert.ok(s.licenseUrl.startsWith('https://github.com/'));assert.ok(s.summary && s.caution);}});


test('task phrases find existing skills without extra categories', () => {
  for (const [query, id, category, platform] of [
    ['做网页', 'frontend-design', 'design', 'Claude Code'],
    ['测试网页', 'webapp-testing', 'dev', 'Claude Code'],
    ['查论文', 'huggingface-papers', 'research', 'Codex'],
    ['查文献', 'huggingface-papers', 'research', 'Codex'],
    ['调试代码', 'systematic-debugging', 'dev', 'Codex'],
    ['手机界面', 'expo-native-ui', 'design', 'Codex'],
    ['动效', 'expo-animation', 'design', 'Codex'],
    ['设计系统', 'expo-design-system', 'design', 'Codex'],
  ]) {
    assert.ok(filter(skills, {query, category, platform}).some(skill => skill.id === id), query);
  }
});
test('Expo published platform support preserves the original format filter', () => {
  for (const platform of ['Codex', 'Claude Code', 'Agent Skills']) {
    const ids = filter(skills, {platform}).filter(skill => skill.publisher === 'Expo').map(skill => skill.id);
    for (const id of ['expo-native-ui', 'expo-router', 'expo-data-fetching', 'expo-animation', 'expo-design-system', 'expo-upgrade']) {
      assert.ok(ids.includes(id), platform + ': ' + id);
    }
  }
});

function searchField(initial='') {
  const field=Object.assign(new EventTarget(),{value:initial});
  let query=initial;
  const changes=[];
  bindCommittedSearch(field,()=>query,value=>{query=value;changes.push(value);});
  const emit=(type,value=field.value,isComposing=false)=>{
    field.value=value;
    field.dispatchEvent(Object.assign(new Event(type),{isComposing}));
  };
  return {emit,changes,setQuery:value=>{query=field.value=value;}};
}
test('search waits for confirmed Chinese input even if final input comes before compositionend',()=>{
  const {emit,changes}=searchField('调试代码');
  emit('compositionstart');
  emit('input','zuo',true);
  emit('input','做网页');
  assert.deepEqual(changes,[]);
  emit('compositionend');
  emit('input');
  assert.deepEqual(changes,['做网页']);
});
test('search supports compositionend before final input, ordinary typing, and clearing',()=>{
  const {emit,changes,setQuery}=searchField();
  emit('input','p');
  emit('input','pin',true);
  emit('compositionend','p');
  emit('input','论文');
  emit('input','');
  setQuery('做网页');
  emit('input','');
  emit('input','');
  assert.deepEqual(changes,['p','论文','','']);
});

test('general web building can be found by task using the Codex design filter',()=>{
  const options={category:'design',platform:'Codex'};
  for(const query of ['做网页','设计网页']) {
    assert.ok(filter(skills,{...options,query}).some(skill=>skill.id==='frontend-ui-engineering'), query);
  }
  assert.ok(filter(skills,{...options,platform:'Claude Code',query:'做网页'}).some(skill=>skill.id==='frontend-design'));
  assert.ok(filter(skills,{...options,query:'手机界面'}).some(skill=>skill.id==='expo-native-ui'));
  assert.ok(!filter(skills,{category:'dev',platform:'Codex',query:'做网页'}).some(skill=>skill.id==='frontend-ui-engineering'));
});

test('Chinese task phrases recognize a leading Codex or Claude Code name',()=>{
  for(const [query,expected] of [
    ['用 Codex 做网页',['frontend-ui-engineering']],
    ['用Codex做网页',['frontend-ui-engineering']],
    ['用Ｃｏｄｅｘ　做网页',['frontend-ui-engineering']],
    ['用 Codex 查论文',['huggingface-papers']],
    ['用 Claude Code 做网页',['frontend-design','frontend-ui-engineering']],
    ['用Claude Code 调试代码',['systematic-debugging']],
  ]) assert.deepEqual(filter(skills,{query}).map(item=>item.id).sort(),expected,query);
});
test('Chinese task phrases preserve explicit filters and normal literal search',()=>{
  const query='用 Codex 做网页';
  assert.deepEqual(filter(skills,{query,platform:'Claude Code'}),[]);
  assert.deepEqual(filter(skills,{query,category:'research'}),[]);
  assert.deepEqual(filter(skills,{query,category:'design',platform:'Codex'}).map(item=>item.id),['frontend-ui-engineering']);
  assert.deepEqual(filter(skills,{query:'Codex 做网页'}).map(item=>item.id),['frontend-ui-engineering']);
  assert.deepEqual(filter(sample,{query:'用 Codex'}),[]);
  assert.deepEqual(filter(skills,{query:'用 Codex 查不存在'}),[]);
  assert.deepEqual(filter(skills,{query:'用 NotAPlatform 做网页'}),[]);
});

test('browser testing is discoverable as a development task on supported platforms',()=>{
  const ids=options=>filter(skills,options).map(skill=>skill.id);
  assert.deepEqual(ids({query:'用 Codex 测试网页'}),['playwright-cli']);
  assert.deepEqual(ids({query:'网页测试',category:'dev',platform:'Codex'}),['playwright-cli']);
  assert.ok(ids({query:'浏览器测试',category:'dev',platform:'Claude Code'}).includes('playwright-cli'));
  assert.ok(ids({query:'测试网页',category:'dev',platform:'Claude Code'}).includes('webapp-testing'));
  assert.ok(!ids({query:'测试网页',category:'design',platform:'Codex'}).includes('playwright-cli'));
});

test('named corrections prefill the required entry without changing other feedback links',()=>{
  const skill='网页测试 & 截图 + UI';
  const params=(kind,title)=>new URL(issueUrl(kind,title)).searchParams;
  const correction=params('correction',skill);
  assert.equal(correction.get('title'),'[纠错] '+skill);
  assert.equal(correction.get('entry'),skill);
  assert.equal(correction.get('template'),'correction.yml');
  assert.deepEqual([...params('correction')],[['template','correction.yml']]);
  for(const kind of ['submission','feedback']) assert.equal(params(kind,skill).get('entry'),null);
});

test('editable PowerPoint is searchable by task without mixing design and platform filters',()=>{
  const ids=options=>filter(skills,options).map(x=>x.id);
  for(const query of ['做PPT','做 PPT','做幻灯片','可编辑 PPTX','做演示文稿','PowerPoint','用 Codex 做 PPT','用Claude Code 做幻灯片']){
    assert.deepEqual(ids({query}),['rich627-slides'],query);
  }
  assert.deepEqual(ids({query:'用 Codex 做PPT',category:'design',platform:'Codex'}),['rich627-slides']);
  assert.deepEqual(ids({query:'用 Codex 做 PPT',platform:'Claude Code'}),[]);
  assert.deepEqual(ids({query:'做PPT',category:'dev'}),[]);
  assert.deepEqual(ids({query:'用 Codex 做网页'}),['frontend-ui-engineering']);
  assert.deepEqual(ids({query:'用 Codex 测试网页'}),['playwright-cli']);
});

test('Copilot CLI finds the existing web-testing skill without overriding explicit filters',()=>{
  const platform='GitHub Copilot CLI';
  const ids=options=>filter(skills,options).map(skill=>skill.id);
  for(const query of ['用 Copilot 测试网页','用GitHub Copilot CLI测试网页','用GitHubCopilotCLI网页测试','Copilot 测试网页']){
    assert.deepEqual(ids({query}),['playwright-cli'],query);
  }
  assert.deepEqual(ids({query:'网页测试',platform,category:'dev'}),['playwright-cli']);
  assert.deepEqual(ids({query:'用 Copilot 测试网页',platform:'Codex'}),[]);
  assert.deepEqual(ids({query:'用 GitHub Copilot 测试网页',category:'design'}),[]);
  assert.deepEqual(ids({query:'用 Copilot 做 PPT'}),[]);
  assert.deepEqual(ids({query:'GitHub Copilot CLI'}),['playwright-cli']);
});

test('Git does not match the new Copilot platform by partial name',()=>{
  const ids=options=>filter(skills,options).map(skill=>skill.id).sort();
  assert.deepEqual(ids({query:'Git'}),['finishing-a-development-branch','using-git-worktrees']);
  assert.deepEqual(ids({query:'Git',platform:'GitHub Copilot CLI'}),[]);
});

test('existing-site accessibility auditing is discoverable under Development and Testing',()=>{
  const ids=options=>filter(skills,options).map(skill=>skill.id);
  for(const query of ['用 Codex 检查网页无障碍','用 Claude Code 无障碍检查','WCAG','网页无障碍审查','a11y','屏幕阅读器']){
    assert.deepEqual(ids({query,category:'dev'}),['accessibility-engineering'],query);
  }
  assert.deepEqual(ids({query:'用 Codex 检查网页无障碍',category:'design'}),[]);
  assert.deepEqual(ids({query:'用 Claude Code 无障碍检查',platform:'Codex'}),[]);
  assert.deepEqual(ids({query:'用 Copilot 检查网页无障碍'}),[]);
  assert.ok(ids({query:'无障碍',category:'design'}).includes('frontend-ui-engineering'));
  assert.deepEqual(ids({query:'用 Codex 测试网页'}),['playwright-cli']);
});

test('citation verification is discoverable without replacing paper discovery', () => {
  const ids = options => filter(skills, options).map(skill => skill.id);
  for (const query of ['核对参考文献','DOI 转 BibTeX','用 Codex 核对引用','用 Claude Code 整理参考文献']) {
    assert.deepEqual(ids({query, category:'research'}), ['citation-management'], query);
  }
  assert.deepEqual(ids({query:'DOI 转 BibTeX',category:'dev'}),[]);
  assert.deepEqual(ids({query:'用 Claude Code 核对引用',platform:'Cursor'}),[]);
  assert.ok(ids({query:'查论文',category:'research'}).includes('huggingface-papers'));
});

test('Arduino sketch compilation is discoverable in Development and Testing', () => {
  const ids = options => filter(skills, options).map(skill => skill.id);
  for (const query of ['Arduino CLI','编译 Arduino','Arduino 编译报错','用 Codex 编译 Arduino']) {
    assert.deepEqual(ids({query, category:'dev'}), ['arduino-cli-skill'], query);
  }
  assert.deepEqual(ids({query:'Arduino CLI', category:'design'}), []);
  assert.deepEqual(ids({query:'编译 Arduino', platform:'GitHub Copilot CLI'}), []);
  assert.deepEqual(ids({query:'用 Codex 测试网页'}), ['playwright-cli']);
});

test('editable Excel workbooks are discoverable in Research and Data with documented platform only', () => {
  const ids = options => filter(skills, options).map(skill => skill.id);
  for (const query of ['做 Excel 表格', 'Excel 公式', 'XLSX', '用 Claude Code 做 Excel 表格']) {
    assert.deepEqual(ids({query,category:'research'}), ['anthropic-xlsx'], query);
  }
  assert.deepEqual(ids({query:'Excel 公式',platform:'Claude Code'}), ['anthropic-xlsx']);
  assert.deepEqual(ids({query:'Excel 公式',platform:'Codex'}), []);
  assert.deepEqual(ids({query:'Excel 公式',category:'dev'}), []);
  assert.ok(ids({query:'查论文',category:'research'}).includes('huggingface-papers'));
});

test('editable Word documents and review tasks are discoverable in Writing and Workflow', () => {
  const ids = options => filter(skills, options).map(skill => skill.id);
  for (const query of ['做 Word 文档','Word 修订痕迹','编辑 DOCX','用 Claude Code 做 Word 文档','Word 排版']) {
    assert.deepEqual(ids({query,category:'writing'}), ['anthropic-docx'], query);
  }
  assert.deepEqual(ids({query:'Word 修订痕迹',platform:'Claude Code'}), ['anthropic-docx']);
  assert.deepEqual(ids({query:'Word 修订痕迹',platform:'Codex'}), []);
  assert.deepEqual(ids({query:'Word 排版',category:'research'}), []);
  assert.deepEqual(ids({query:'Excel 公式',category:'research'}), ['anthropic-xlsx']);
});

test('spreadsheet formula recalculation is discoverable without implying broader client support', () => {
  const ids = options => filter(skills, options).map(skill => skill.id);
  for (const query of ['Excel 公式重算','重算公式','用 Claude Code 重算公式']) {
    assert.deepEqual(ids({query,category:'research'}), ['anthropic-xlsx'], query);
  }
  assert.deepEqual(ids({query:'Excel 公式重算',platform:'Codex'}), []);
  assert.deepEqual(ids({query:'重算公式',category:'writing'}), []);
});

test('omitting the space between Chinese and Latin words does not change search results', () => {
  const ids = options => filter(skills, options).map(skill => skill.id);
  for (const [compact, spaced, id] of [
    ['Excel公式','Excel 公式','anthropic-xlsx'],
    ['做Excel表格','做 Excel 表格','anthropic-xlsx'],
    ['Word排版','Word 排版','anthropic-docx'],
    ['用Claude Code做Word文档','用 Claude Code 做 Word 文档','anthropic-docx'],
    ['编译Arduino','编译 Arduino','arduino-cli-skill'],
    ['DOI转BibTeX','DOI 转 BibTeX','citation-management'],
    ['可编辑ＰＰＴＸ','可编辑 PPTX','rich627-slides'],
  ]) {
    assert.deepEqual(ids({query:compact}), [id], compact);
    assert.deepEqual(ids({query:compact}), ids({query:spaced}), compact);
  }
  assert.deepEqual(ids({query:'Excel公式',platform:'Codex'}), []);
  assert.deepEqual(ids({query:'Word排版',category:'research'}), []);
  assert.deepEqual(ids({query:'Excel不存在'}), []);
  // A platform phrase must still be read as one before its words are separated.
  assert.ok(ids({query:'用Codex测试'}).includes('test-driven-development'));
});
