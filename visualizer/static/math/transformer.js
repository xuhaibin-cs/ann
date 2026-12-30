import { initLanguage, language, t } from "../core/language.js";
import { chapters as chineseChapters, english } from "./transformer-curriculum.js";
import { vocab, examples, dimensions, defaults, forward, trainingTrace, nextDistribution } from "./transformer-math.js";
import { renderMap } from "./transformer-map.js";

const $ = id => document.getElementById(id);
const settings = { ...defaults };
const esc = text => String(text).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
const pretty = n => Number.isFinite(n) ? n.toFixed(3) : "−∞";
const short = n => new Intl.NumberFormat(language, { notation: "compact", maximumFractionDigits: 1 }).format(n);
const englishVocab = ["<start>", "I", "study", "attention", "math", "like", "models", "<end>"];
const tokenLabel = id => t(englishVocab[id], vocab[id]);
const labels = ids => ids.map(tokenLabel);
const courseChapters = () => chineseChapters.map(([id, label, title, intro, equation, explanation]) => {
  const [enLabel, enTitle, enIntro, enExplanation] = english[id];
  return [id, t(enLabel, label), t(enTitle, title), t(enIntro, intro), id === "cost" ? t("Attention compute Θ(T²d)    KV cache 2·L·B·hKV·T·dₕ elements", equation) : equation, t(enExplanation, explanation)];
});
const option = (value, text, current) => `<option value="${value}" ${String(current) === String(value) ? "selected" : ""}>${esc(text)}</option>`;
const select = (key, title, list, value) => `<label>${title}<select data-setting="${key}">${list.map(([v,t]) => option(v,t,value)).join("")}</select></label>`;
const numeric = (key, title, value, min, max, step) => `<label>${title}<input data-number="${key}" type="number" value="${value}" min="${min}" max="${max}" step="${step}"></label>`;
const stats = entries => `<div class="stats">${entries.map(([label,value]) => `<div class="stat"><b>${esc(value)}</b><span>${esc(label)}</span></div>`).join("")}</div>`;
function table(title, rows, rowLabels = [], colLabels = [], color = false, highlight = -1) {
  return `<div class="matrix" tabindex="0"><table><caption>${esc(title)}</caption><thead><tr><th scope="col">${t("Row","行")}</th>${rows[0].map((_,j) => `<th scope="col">${esc(colLabels[j] ?? j + 1)}</th>`).join("")}</tr></thead><tbody>${rows.map((row,i) => `<tr class="${i === highlight ? "chosen" : ""}"><th scope="row">${esc(rowLabels[i] ?? i + 1)}</th>${row.map(n => `<td ${Number.isFinite(n) ? color ? `style="background:rgba(72,183,150,${.08 + .78*n})"` : "" : 'class="masked"'}>${pretty(n)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}
const bars = (p, target = -1) => p.map((n,i) => `<div class="bar ${i===target?"marked":""}"><span>${esc(tokenLabel(i))}</span><div class="track" aria-hidden="true"><div class="fill" style="width:${100*n}%"></div></div><span>${(100*n).toFixed(1)}%</span></div>`).join("");
let example = 0, query = 2, layer = 0, head = 0, rate = .12, context = 2048, cacheHeads = 8, mapView = "paper";

function page() {
  const index = chineseChapters.findIndex(([id]) => "#" + id === location.hash);
  return index < 0 ? 0 : index;
}
function renderLab(keepControls = false) {
  const [id] = chineseChapters[page()];
  const sequence = examples[example];
  const ids = sequence.slice(0,-1);
  const tokens = labels(ids);
  const model = forward(ids, settings);
  const block = model.blocks[layer];
  const trace = block.traces[head];
  $("tokens").hidden = id === "cost";
  $("tokens").innerHTML = tokens.map((token,i) => `<button type="button" data-token="${i}" aria-pressed="${i===query}">${i+1} · ${esc(token)}</button>`).join("");
  const layerControl = select("layer",t("Model layer", "模型层"),[[0,t("Layer 1", "第 1 层")],[1,t("Layer 2", "第 2 层")]],layer);
  const headControl = select("head",t("Attention head", "注意力头"),[[0,t("Head 1", "头 1")],[1,t("Head 2", "头 2")]],head);
  const maskControl = select("causal",t("Visibility", "可见范围"),[[true,t("Causal", "因果")],[false,t("Bidirectional", "双向")]],settings.causal);
  const positionControl = select("position",t("Position encoding", "位置方案"),[["rope","RoPE"],["absolute",t("Add sinusoids", "正弦相加")],["none",t("None", "无位置编码")]],settings.position);
  const controls = [];
  let view;
  switch(id) {
    case "embedding":
      view = table(t("Embedding lookup X", "查表结果 X"),model.embedded,tokens,[],false,query); break;
    case "position":
      controls.push(positionControl,numeric("base",t("Frequency base", "频率基数"),settings.base,2,100000,1));
      view = settings.position === "rope" ? table(t("Rotated Q, layer 1, head 1", "第一层、第一个头旋转后的 Q"),model.blocks[0].traces[0].query,tokens,[],false,query)
        : table(t("Input vectors X", "进入模型的向量 X"),model.input,tokens,[],false,query);
      break;
    case "projections":
      controls.push(layerControl,headControl);
      view = [[t("Queries Q", "Q 查询"),trace.query],[t("Keys K", "K 键"),trace.key],[t("Values V", "V 值"),trace.value]].map(([name,rows]) => table(name,rows,tokens,[],false,query)).join("");
      break;
    case "attention":
    case "mask":
      controls.push(layerControl,headControl,maskControl,select("scale",t("Dot-product scaling", "点积缩放"),[[true,"÷ √dₕ"],[false,t("Off", "关闭")]],settings.scale),numeric("attentionTemperature",t("Attention temperature", "注意力温度"),settings.attentionTemperature,.1,5,.1));
      view = table(t("Masked scores S + M", "掩码后的分数 S + M"),trace.masked,tokens,tokens,false,query) + table(t("Attention weights A", "注意力权重 A"),trace.attention,tokens,tokens,true,query)
        + stats([[t("Sum of selected row", "所选行权重之和"),pretty(trace.attention[query].reduce((a,b)=>a+b,0))]]) + table(t("Weighted result AV for the selected query", "所选查询的加权结果 AV"),[trace.mixed[query]],[tokens[query]]);
      break;
    case "heads":
      controls.push(layerControl);
      view = block.traces.map((headTrace,i) => table(t(`Head ${i+1} weights`, `头 ${i+1} 的权重`),headTrace.attention,tokens,tokens,true,query)).join("")
        + table(t("Concatenated heads", "拼接各头"),block.combined,tokens,[],false,query) + table(t("Output projection", "输出投影"),block.projected,tokens,[],false,query);
      break;
    case "norm":
      controls.push(layerControl,select("norm",t("Normalization", "归一化"),[["rms","RMSNorm"],["layer","LayerNorm"]],settings.norm));
      view = table(t("Residual path at the selected position", "选中位置的残差路径"),[block.x[query],block.normalized[query],block.projected[query],block.residual[query],block.next[query]],["X","Norm(X)",t("Attention","注意力"),t("X + Attention","X + 注意力"),t("Block output", "区块输出")]);
      break;
    case "ffn":
      controls.push(layerControl,select("activation",t("Feed-forward activation", "前馈形式"),[["swiglu","SwiGLU"],["relu","ReLU"]],settings.activation));
      view = table(t("Hidden features at the selected position", "选中位置的隐层"),[block.gate[query],block.activated[query]],[t("Linear projection", "线性投影"),t("After activation", "激活后")]) + table(t("FFN projected to the model dimension", "FFN 回到模型维度"),[block.ffn[query]],[tokens[query]]);
      break;
    case "loss":
    case "gradient": {
      const training = trainingTrace(sequence,settings,rate);
      if (id === "loss") {
        const causal = forward(ids,{...settings,causal:true});
        view = stats([[t("Target at this position", "本位置的目标"),tokenLabel(training.targets[query])],[t("Negative log-likelihood at this position", "本位置负对数似然"),pretty(training.losses[query])],[t("Sequence perplexity", "序列困惑度"),pretty(Math.exp(training.loss))]]) + bars(causal.probabilities[query],training.targets[query]);
      } else {
        controls.push(numeric("rate",t("SGD learning rate", "SGD 学习率"),rate,0,1,.01));
        view = stats([[t("Mean loss before update", "更新前平均损失"),pretty(training.loss)],[t("After one update", "一步更新后"),pretty(training.updatedLoss)],[t("∂L/∂WU₁,₁ (analytic)", "∂L/∂WU₁,₁（解析）"),training.grad[0][0].toFixed(6)],[t("Central difference check", "中心差分校验"),training.numeric.toFixed(6)]]) + table(t("Logit gradients for this position (before sequence averaging)", "选中位置的 logits 梯度（求序列平均前）"),[training.errors[query]],[tokens[query]],labels(vocab.map((_, i) => i)));
      }
      break;
    }
    case "generation": {
      controls.push(numeric("generationTemperature",t("Sampling temperature", "采样温度"),settings.generationTemperature,.1,5,.1),numeric("topK",t("Candidate count k", "候选数量 k"),settings.topK,1,vocab.length,1));
      const p = nextDistribution(ids,settings);
      const greedy = p.indexOf(Math.max(...p));
      view = stats([[t("Current context", "当前上下文"),tokens.join(" · ")],[t("Greedy choice", "贪心选择"),tokenLabel(greedy)],[t("Retained candidates", "保留候选数"),p.filter(value => value > 0).length]])
        + t("<p>Change the temperature or k to see the next-token distribution. The highlighted token is the greedy choice.</p>", "<p>改变温度或 k，观察下一步的采样分布。高亮项是贪心选择。</p>")
        + bars(p,greedy);
      break;
    }
    case "cost": {
      controls.push(numeric("context",t("Context length T", "上下文长度 T"),context,1,131072,1),numeric("cacheHeads",t("KV heads", "KV 头数"),cacheHeads,1,32,1));
      const elements = 2 * 32 * cacheHeads * context * 128;
      view = t("<p>This example uses 32 layers, 32 query heads, 128 dimensions per head, and a batch size of one. Each cached element uses 2 bytes.</p>", "<p>计算示例采用 32 层、32 个查询头、每头 128 维、批次 1。缓存以每元素 2 字节计算。</p>")
        + stats([[t("Full attention scores per layer", "每层全注意力分数数目"),short(32*context**2)],[t("Scores per layer for one decoding step", "单步解码每层分数数目"),short(32*context)],[t("KV cache across all layers", "全部层的 KV 缓存"),(elements*2/2**20).toLocaleString(language)+" MiB"]]);
      break;
    }
    default:
      view = stats([[t("Sequence length T", "序列长度 T"),ids.length],[t("Model dimension d", "模型维度 d"),dimensions.model],[t("Attention heads per layer h", "每层注意力头 h"),dimensions.heads],[t("Head dimension dₕ", "每头维度 dₕ"),dimensions.head]])
        + table(t("Selected token from embedding to final representation", "所选位置从嵌入到最后一层的向量"),[model.input[query],model.blocks[0].next[query],model.final[query]],[t("Input", "输入"),t("After the first block", "第一层后"),t("Final normalization", "最终归一化")])
        + t("<p>Vocabulary probabilities for the selected position</p>", "<p>所选位置的词表概率</p>") + bars(model.probabilities[query],sequence[query+1]);
  }
  if (!keepControls) $("controls").innerHTML = controls.join("");
  $("visual").innerHTML = view;
  // Training and generation always use the causal mask, whatever the mask chapter shows.
  const causal = settings.causal || ["loss", "gradient", "generation"].includes(id);
  const found = renderMap($("map-drawing"), mapView, id, { ...settings, causal }, courseChapters());
  for (const button of $("map-views").children) button.setAttribute("aria-pressed", button.dataset.map === mapView);
  $("map-note").textContent = mapView === "course" ? t("The model this course computes. Numbers match the chapters. Select a part to open it.", "本课实际计算的模型。编号对应章节，点击部件可跳转。")
    : !found && id !== "pipeline" ? t("The paper's figure does not draw this topic. Open Course Model to see where it fits.", "论文的图没有画出本章内容，请切换到“本课模型”查看它的位置。")
    : t("Read from bottom to top. Numbers match the chapters. The course computes a decoder only, without the encoder or cross-attention, and normalizes before each sublayer.", "从下往上看，编号对应章节。本课只计算解码器，没有编码器和交叉注意力，并在每个子层之前做归一化。");
}

function renderPage() {
  const chapters = courseChapters();
  $("example").innerHTML = examples.map((sequence,i) => option(i,labels(sequence).slice(1,-1).join(" · "),example)).join("");
  const index = page();
  const [id,,title,intro,equation,explanation] = chapters[index];
  $("lesson-title").textContent = title;
  $("intro").textContent = intro;
  $("equation").textContent = equation;
  $("explanation").textContent = explanation;
  const related = $("related-lab");
  const training = id === "loss" || id === "gradient";
  related.href = training ? "../index.html?view=training" : "../index.html?view=transformer";
  related.textContent = training ? t("Train the full model in the lab →", "在模型实验室训练完整模型 →")
    : id === "generation" ? t("Generate text in the lab →", "在模型实验室逐步生成文本 →")
    : t("Inspect the Transformer in the lab →", "在模型实验室查看 Transformer →");
  $("chapters").innerHTML = chapters.map(([key,label],i) => `<a href="#${key}" ${key===id?'aria-current="page"':""}><span>${String(i+1).padStart(2,"0")}</span>${label}</a>`).join("");
  for (const link of document.querySelectorAll(".pipeline a")) {
    if (link.hash === "#" + id) link.setAttribute("aria-current","page");
    else link.removeAttribute("aria-current");
  }
  $("lesson-links").innerHTML = `<span>${index ? `<a href="#${chapters[index-1][0]}">← ${chapters[index-1][1]}</a>` : ""}</span><span>${index < chapters.length-1 ? `<a href="#${chapters[index+1][0]}">${chapters[index+1][1]} →</a>` : ""}</span>`;
  renderLab();
}
$("example").addEventListener("change",event => { example = Number(event.target.value); renderLab(true); });
$("tokens").addEventListener("click",event => {
  const button = event.target.closest("[data-token]");
  if (!button) return;
  query = Number(button.dataset.token);
  renderLab(true);
  $("tokens").querySelector(`[data-token="${query}"]`).focus();
});
$("controls").addEventListener("change",event => {
  const field = event.target;
  const key = field.dataset.setting ?? field.dataset.number;
  if (!key) return;
  const old = { layer,head,rate,context,cacheHeads,...settings }[key];
  const value = field.dataset.number ? (field.validity.valid && field.value !== "" ? Number(field.value) : old)
    : typeof old === "number" ? Number(field.value) : typeof old === "boolean" ? field.value === "true" : field.value;
  field.value = value;
  if (key === "layer") layer = value;
  else if (key === "head") head = value;
  else if (key === "rate") rate = value;
  else if (key === "context") context = value;
  else if (key === "cacheHeads") cacheHeads = value;
  else settings[key] = value;
  renderLab(true);
});
window.addEventListener("hashchange",renderPage);
$("map-views").addEventListener("click",event => {
  const button = event.target.closest("[data-map]");
  if (!button) return;
  mapView = button.dataset.map;
  renderLab(true);
});
const wide = window.matchMedia("(min-width: 1280px)");
const fitMap = () => { $("map").open = wide.matches; };
wide.addEventListener("change",fitMap);
fitMap();
initLanguage(renderPage);
