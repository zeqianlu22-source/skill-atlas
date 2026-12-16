import test from 'node:test';
import assert from 'node:assert/strict';
import { canRecoverByClearingPlatform } from '../catalog.mjs';
import { skills } from '../data.mjs';

test('offers platform-only search recovery only when that one change finds a skill',()=>{
 const copilot={query:'用 Copilot 测试网页',category:'dev',platform:'Codex',order:'name'};
 const codex={query:'用 Codex 做网页',category:'design',platform:'Claude Code'};
 for(const [state,want] of [
  [copilot,true],[codex,true],[{...copilot,category:'design'},false],
  [{...copilot,query:'找不到的任务'},false],[{...copilot,platform:''},false],
  [{...copilot,platform:'GitHub Copilot CLI'},false]
 ]) assert.equal(canRecoverByClearingPlatform(skills,state),want,JSON.stringify(state));
 assert.deepEqual(copilot,{query:'用 Copilot 测试网页',category:'dev',platform:'Codex',order:'name'});
});
