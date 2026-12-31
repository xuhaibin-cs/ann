import assert from 'node:assert/strict';
import vm from 'node:vm';
import {createRequire} from 'node:module';
const {parseHTML} = createRequire(import.meta.url)('linkedom');
const url=new URL('/math/#pipeline', process.env.MINIANN_TEST_URL ?? 'http://127.0.0.1:8765');
async function get(url) {
  const response = await fetch(url);
  assert.equal(response.status, 200, String(url));
  return response.text();
}

const {document, window} = parseHTML(await get(url));
const by = id => document.getElementById(id);
Object.defineProperty(by('language'), 'value', {writable: true});
window.matchMedia = () => ({matches: true, addEventListener() {}});
const context = vm.createContext({window, document, location: url});
const cache = new Map();
function load(identifier) {
  if (!cache.has(identifier)) {
    cache.set(identifier, get(identifier).then(source => new vm.SourceTextModule(source, {context, identifier})));
  }
  return cache.get(identifier);
}

const entry = document.querySelector('script[type=module]').getAttribute('src');
const mod = await load(new URL(entry, url).href);
await mod.link((specifier, ref) => load(new URL(specifier, ref.identifier).href));
await mod.evaluate();

const fire = (element, type) => element.dispatchEvent(new window.Event(type, {bubbles: true}));
function open(chapter) {
  url.hash = chapter;
  fire(window, 'hashchange');
}
const vis = () => by('visual').textContent;
const pick = i => fire(by('tokens').querySelector(`[data-token="${i}"]`), 'click');
const controls = () => by('controls');
const presetReadout = () => by('map-drawing').dataset.preset;
assert.equal(presetReadout(), 'full-rank');
assert.match(vis(), /2\.495.*0\.428/);
Object.defineProperty(by('preset'), 'value', {value: 'full-rank', writable: true});
function preset(value) {
  by('preset').value = value;
  fire(by('preset'), 'change');
}

function change(key, value, valid = true) {
  const field = controls().querySelector(`[data-setting="${key}"],[data-number="${key}"]`);
  assert.ok(field, key);
  // LinkeDOM does not model select values or numeric input validity like browsers do.
  Object.defineProperties(field, {
    value: {value: String(value), writable: true, configurable: true},
    validity: {value: {valid}, configurable: true},
  });
  fire(field, 'change');
}

const chapters = {
  pipeline: ['Next-token probabilities', '下一 token 概率'],
  embedding: ['Embedding lookup', '查表结果'],
  position: ['Rotated Q̂', '旋转后的 Q̂'],
  projections: ['Pre-RoPE linear projection Q', '线性投影 Q'],
  attention: ['Scores S + M before dividing', '除以注意力温度 τ_att'],
  mask: ['Attention weights', '注意力权重'],
  heads: ['Concatenated heads', '拼接各头'],
  norm: ['Residual path', '残差路径'],
  ffn: ['Hidden features', '隐层'],
  loss: ['Probability of the actual next token', '真实下一 token 的预测概率'],
  gradient: ['temporary step', '临时更新一步'],
  generation: ['Greedy choice before training', '训练前的贪心选择'],
  cost: ['KV cache across all layers', '全部层的 KV 缓存'],
};
for (const [lang,i] of [['en',0],['zh-CN',1]]) {
  by('language').value=lang;fire(by('language'),'change');
  for(const [id,expected] of Object.entries(chapters)) {
    open(id);
    for (const choice of ['full-rank','low-rank']) {
      preset(choice);
      assert.equal(presetReadout(),choice,id);
      assert.ok(by('equation').textContent.length,id);
      assert.ok(vis().includes(expected[i]),id);
      assert.equal(by('tokens').hidden,id==='cost',id);
    }
  }
}
console.log('13 chapters loaded for both presets in both languages.');
open('pipeline');
preset('full-rank');pick(2);
assert.match(vis(),/数学[0-9.]+%41\.1%/);
assert.match(vis(),/模型[0-9.]+%45\.2%/);
assert.match(vis(),/2\.495.*0\.428/);
assert.match(vis(),/数值秩为 7/);
assert.deepEqual([...by('visual').querySelectorAll('.training-loss li span:last-child')].map(n=>n.textContent),['0','20','40','60','80','100','120']);
assert.match(by('map-note').textContent,/满秩初始化（种子 101）/);
open('generation');pick(2);
assert.match(vis(),/数学[0-9.]+%41\.1%/);
assert.match(vis(),/模型[0-9.]+%45\.2%/);
preset('low-rank');
assert.match(vis(),/数学11\.8%18\.4%/);
assert.match(vis(),/模型26\.0%19\.7%/);
assert.match(by('map-note').textContent,/低秩瓶颈/);
open('pipeline');pick(2);
assert.match(vis(),/数学11\.8%18\.4%/);
assert.match(vis(),/2\.004.*0\.702/);
assert.match(vis(),/种子为 42/);
assert.match(vis(),/0\.274653/);
assert.match(vis(),/数值秩为 2/);
assert.match(vis(),/最终归一化后的 H/);
open('position');assert.match(by('explanation').textContent,/从 0 开始.*模型维度 d.*每头维度/);
change('position','absolute');assert.match(vis(),/进入模型的向量 X/);
change('position','none');assert.match(vis(),/进入模型的向量 X/);
change('position','rope');
open('projections');assert.equal(by('visual').querySelectorAll('table').length,5);
change('position','none');assert.equal(by('visual').querySelectorAll('table').length,3);
change('position','rope');change('layer',1);change('head',1);
assert.equal(by('visual').querySelectorAll('table').length,5);
open('attention');assert.match(by('equation').textContent,/√dₕ/);
fire(by('map-views').querySelector('[data-map="course"]'),'click');
change('scale',false);assert.doesNotMatch(by('equation').textContent,/√dₕ/);
assert.doesNotMatch(by('map-drawing').textContent,/√dₕ/);
change('attentionTemperature',.1);assert.match(by('map-drawing').textContent,/÷ τ_att/);
change('attentionTemperature',5);assert.match(vis(),/1\.000/);
change('attentionTemperature',1);change('scale',true);
open('mask');assert.match(by('equation').textContent,/exp\(−∞\) = 0/);
assert.match(by('equation').textContent,/S = Q̂K̂ᵀ/);
change('causal',false);assert.doesNotMatch(vis(),/−∞/);assert.match(by('equation').textContent,/Mᵢⱼ = 0\nA/);
open('pipeline');pick(2);assert.match(vis(),/学习当前因果前缀/);
assert.equal(by('visual').querySelector('.bar.marked span:last-child').textContent,'11.8%');
assert.match(by('map-drawing').textContent,/因果掩码/);
const pipelineDistribution = () => [...by('visual').querySelectorAll('.bar span:last-child')].map(n=>n.textContent);
const beforeFutureChange = pipelineDistribution();
Object.defineProperty(by('example'),'value',{value:'2',writable:true,configurable:true});
fire(by('example'),'change');
assert.equal(by('visual').querySelector('.bar.marked span').textContent,'模型');
assert.deepEqual(pipelineDistribution(),beforeFutureChange);
by('example').value='0';
fire(by('example'),'change');

assert.match(vis(),/数学11\.8%18\.4%/);
open('mask');assert.doesNotMatch(by('equation').textContent,/−∞/);
for (const id of ['projections','heads','norm','ffn']) {
  open(id);
  assert.equal(by('decoder-visibility').hidden,false);
  assert.match(by('decoder-visibility').textContent,/双向/);
}
open('loss');assert.match(vis(),/数学示例中的真实下一 token11\.8%/);
open('mask');change('causal',true);
open('norm');assert.match(vis(),/Y = R \+ FFN\(Norm\(R\)\)/);
const rms=vis();change('norm','layer');assert.notEqual(vis(),rms);change('norm','rms');
open('ffn');assert.match(vis(),/SiLU\(X̃Wg\) ⊙ \(X̃Wu\)/);change('activation','relu');assert.doesNotMatch(vis(),/X̃Wu/);
change('activation','swiglu');
open('gradient');assert.match(vis(),/同一条序列计算损失/);change('rate',0);
const values=[...by('visual').querySelectorAll('.stat b')].map(n=>n.textContent);assert.equal(values[0],values[1]);
open('ffn');change('activation','relu');open('generation');
assert.match(vis(),/1\.929.*1\.340/);assert.match(vis(),/ReLU/);
change('generationTemperature',5);change('topK',1);assert.match(vis(),/1\.929.*1\.340/);
open('ffn');change('activation','swiglu');open('generation');pick(3);
change('generationTemperature',1);change('topK',8);
assert.equal(by('tokens').getAttribute('aria-label'),'选择前缀的最后一个 token');
assert.match(vis(),/数学当前前缀/);assert.match(vis(),/<结束>16\.4%93\.9%/);
pick(2);assert.match(vis(),/学习当前前缀/);assert.match(vis(),/数学11\.8%18\.4%/);
pick(0);assert.match(vis(),/<起始>当前前缀/);
change('generationTemperature',.1);change('topK',1);
assert.match(vis(),/1保留候选数/);
const cells=[...by('visual').querySelectorAll('.training-comparison tbody td')].map(n=>n.textContent);
assert.equal(cells.filter(x=>x==='100.0%').length,2);
change('generationTemperature',5);change('topK',8);
assert.match(vis(),/8保留候选数/);
open('cost');assert.match(vis(),/134,217,728/);assert.match(vis(),/65,536/);assert.match(vis(),/256 MiB/);
const choices=[...controls().querySelector('[data-setting="cacheHeads"]').options].map(o=>Number(o.value));
assert.deepEqual(choices,[1,2,4,8,16,32]);
change('cacheHeads',1);change('context',1);assert.match(vis(),/0\.015625 MiB/);
change('cacheHeads',32);change('context',131072);assert.match(vis(),/549,755,813,888/);assert.match(vis(),/65,536 MiB/);
change('context',131073,false);assert.match(vis(),/65,536 MiB/);
console.log('Control, limit, checkpoint, and training-comparison assertions passed.');
