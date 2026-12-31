import { initLanguage, language, t } from "../core/language.js";
import { chapters as chineseChapters, english } from "./transformer-curriculum.js";
import { vocab, examples, dimensions, defaults, initializationPresets, forward, trainingTrace, nextDistribution, trainingConfig, trainOutputProjection } from "./transformer-math.js";
import { renderMap } from "./transformer-map.js";

const $ = id => document.getElementById(id);
const settings = { ...defaults };
const esc = text => String(text).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
const pretty = n => Number.isFinite(n) ? n.toFixed(3) : "−∞";
const percent = n => (100 * n).toFixed(1) + "%";
const englishVocab = ["<start>", "I", "study", "attention", "math", "like", "models", "<end>"];
const tokenLabel = id => t(englishVocab[id], vocab[id]);
const labels = ids => ids.map(tokenLabel);
const courseChapters = () => chineseChapters.map(([id, label, title, intro, equation, explanation]) => {
  const [enLabel, enTitle, enIntro, enExplanation, enEquation = equation] = english[id];
  return [id, t(enLabel, label), t(enTitle, title), t(enIntro, intro), id === "cost" ? t("Attention compute Θ(T²d)    KV cache 2·L·B·hKV·T·dₕ elements", equation) : t(enEquation, equation), t(enExplanation, explanation)];
});
const option = (value, text, current) => `<option value="${value}" ${String(current) === String(value) ? "selected" : ""}>${esc(text)}</option>`;
const select = (key, title, list, value) => `<label>${title}<select data-setting="${key}">${list.map(([v,t]) => option(v,t,value)).join("")}</select></label>`;
const numeric = (key, title, value, min, max, step) => `<label>${title}<input data-number="${key}" type="number" value="${value}" min="${min}" max="${max}" step="${step}"></label>`;
const stats = entries => `<div class="stats">${entries.map(([label,value]) => `<div class="stat"><b>${esc(value)}</b><span>${esc(label)}</span></div>`).join("")}</div>`;
function table(title, rows, rowLabels = [], colLabels = [], color = false, highlight = -1, format = pretty) {
  return `<div class="matrix" tabindex="0"><table><caption>${esc(title)}</caption><thead><tr><th scope="col">${t("Row","行")}</th>${rows[0].map((_,j) => `<th scope="col">${esc(colLabels[j] ?? j + 1)}</th>`).join("")}</tr></thead><tbody>${rows.map((row,i) => `<tr class="${i === highlight ? "chosen" : ""}"><th scope="row">${esc(rowLabels[i] ?? i + 1)}</th>${row.map(n => `<td ${Number.isFinite(n) ? color ? `style="background:rgba(72,183,150,${.08 + .78*n})"` : "" : 'class="masked"'}>${format(n)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}
const bars = (p, target = -1) => p.map((n,i) => `<div class="bar ${i===target?"marked":""}"><span>${esc(tokenLabel(i))}</span><div class="track" aria-hidden="true"><div class="fill" style="width:${100*n}%"></div></div><span>${percent(n)}</span></div>`).join("");
const costQueryHeads = 32;
const costKvChoices = [1, 2, 4, 8, 16, 32].map(count => [count, count]);
let generationQuery = examples[0].length - 2;
let example = 0, query = 2, layer = 0, head = 0, rate = .12, context = 2048, cacheHeads = 8, mapView = "paper";

function presetLabel(preset) {
  return preset === "full-rank"
    ? t(`Seeded full rank (${initializationPresets[preset].seed})`, `满秩初始化（种子 ${initializationPresets[preset].seed}）`)
    : t("Low-rank bottleneck", "低秩瓶颈");
}

function initializationDetails(preset, hiddenRank) {
  const active = preset === "full-rank"
    ? t(
        "The default uses seeded uniform draws. E and WU are 8 × 8; so are WQ, WK, WV, and WO in each block. Wg and Wu are 8 × 12 and Wd is 12 × 8. Each has maximum rank 8, which the fixed seed attains.",
        "默认用固定种子的均匀取样。E、WU 与每层的 WQ、WK、WV、WO 都是 8 × 8；Wg 和 Wu 是 8 × 12，Wd 是 12 × 8。它们的最大秩都是 8，此种子的初始矩阵均达到该秩。",
      )
    : t(
        "The original sine initializer writes sin(aᵢ+bⱼ) as sin(aᵢ)cos(bⱼ)+cos(aᵢ)sin(bⱼ). The two outer products give rank at most 2; matrices with the same output width share a row space. With RoPE or no positional encoding, this confines the 8-dimensional residual stream to that shared plane. RMSNorm preserves the plane and LayerNorm centers its final output. Additive sinusoids can introduce directions outside the plane.",
        "原始正弦初始化把 sin(aᵢ+bⱼ) 写成 sin(aᵢ)cos(bⱼ)+cos(aᵢ)sin(bⱼ)，两个外积使秩至多为 2。相同输出宽度的矩阵共享行空间。采用 RoPE 或无位置编码时，8 维残差流局限在同一二维子空间；RMSNorm 保持该子空间，LayerNorm 对最终输出做中心化。正弦相加可引入平面外的方向。",
      );
  const rank = t(
    `The 12 training positions contain 7 distinct causal prefixes. With 8 features and repeated states for repeated prefixes, H has rank at most 7; its numerical rank for these settings is ${hiddenRank}. RMSNorm divides by √(mean(x²)+ε), so its output norm is below √8 and approaches it when mean(x²) is large relative to ε.`,
    `12 个训练位置只有 7 个不同的因果前缀。H 有 8 个特征，相同前缀的隐藏状态重复，所以秩最多为 7；当前配置的数值秩为 ${hiddenRank}。RMSNorm 除以 √(mean(x²)+ε)，输出范数低于 √8，均方远大于 ε 时接近 √8。`,
  );
  return `<details class="initialization-details"><summary>${t("Initialization and hidden-state rank", "初始化与隐藏状态的秩")}</summary><p>${esc(active)}</p><p>${esc(rank)}</p></details>`;
}

function compareTraining(prefix, target, samplingSettings) {
  const { decoder, weights, losses, lossFloor, hiddenRank } = trainOutputProjection(samplingSettings);
  const { seed, epochs, rate } = trainingConfig;
  const { generationTemperature, topK } = samplingSettings;
  const evaluation = { ...decoder, generationTemperature, topK };
  const before = nextDistribution(prefix, evaluation);
  const after = nextDistribution(prefix, evaluation, weights);
  const probabilityRows = before.map((p, i) => [p, after[i]]);
  const epochInterval = epochs / 6;
  const checkpoints = Array.from({length: 7}, (_, i) => i * epochInterval);
  const lossScale = Math.max(...checkpoints.map(epoch => losses[epoch]));
  const lossChart = checkpoints.map(epoch => `<li><span>${pretty(losses[epoch])}</span><div class="loss-scale" aria-hidden="true"><div class="loss-column" style="height:${100 * losses[epoch] / lossScale}%"></div><div class="loss-floor" style="bottom:${100 * lossFloor / lossScale}%"></div></div><span>${epoch}</span></li>`).join("");
  const corpus = examples.map(sequence => labels(sequence).join(" · ")).join(" / ");
  const setup = t(
    `The toy corpus contains three sequences: ${corpus}. Train only WU with sequence-level SGD for ${epochs} epochs, step size ${rate}, and shuffle seed ${seed}. Each epoch visits all three sequences once, in Fisher–Yates order using a 32-bit linear congruential generator. The embeddings and decoder are frozen. The table measures fit to these training examples. Generalization is outside this exercise. A prefix can occur with different next tokens.`,
    `小语料包含三条序列：${corpus}。固定嵌入和解码器，仅对 WU 做逐序列 SGD，训练 ${epochs} 轮，步长 ${rate}，洗牌种子为 ${seed}。每轮用 32 位线性同余生成器做 Fisher–Yates 洗牌，对三条序列各更新一次。表中展示对训练示例的拟合，泛化能力不在本练习的测量范围内。同一个前缀在小语料中可能接不同的下一 token。`,
  );
  const normName = decoder.norm === "rms" ? "RMSNorm" : "LayerNorm";
  const activationName = decoder.activation === "swiglu" ? "SwiGLU" : "ReLU";
  const positionName = ({ rope: "RoPE", absolute: t("Additive sinusoids", "正弦相加"), none: t("No position encoding", "无位置编码") })[decoder.position];
  const positionSetting = decoder.position === "none" ? positionName : `${positionName} (${t("base", "基数")} ${decoder.base})`;
  const scoreSetting = decoder.scale ? t("scaled dot products", "点积缩放开启") : t("unscaled dot products", "点积缩放关闭");
  const decoderDescription = [normName, activationName, positionSetting, scoreSetting,
    `${t("attention temperature", "注意力温度")} ${decoder.attentionTemperature}`].join(" · ");
  const config = t(
    `Both probability columns use the same causal prefix ${labels(prefix).join(" · ")}, sampling temperature ${generationTemperature}, and top-k ${topK}. Training, probabilities, and the loss chart use the current decoder settings. The chart uses raw logits, before sampling controls.`,
    `两列使用同一因果前缀（${labels(prefix).join(" · ")}）、采样温度 ${generationTemperature} 和 top-k ${topK}。训练、概率和损失图使用当前解码器配置，损失按应用采样控件前的原始 logits 计算。`,
  );
  return `<section class="training-comparison" aria-labelledby="comparison-title">
    <h4 id="comparison-title">${t("Same model before and after output-layer training", "同一模型训练输出层前后的对照")}</h4>
    <p>${esc(config)}</p>
    <p>${esc(presetLabel(decoder.preset))} · ${esc(decoderDescription)}</p>
    ${table(t("Next-token probabilities · highlighted row is the example target", "下一 token 概率 · 高亮行是示例目标"), probabilityRows, labels(vocab.map((_, i) => i)), [t("Before training", "训练前"),t("After training", "训练后")], false, target, percent)}
    <p>${esc(setup)}</p>
    ${initializationDetails(decoder.preset, hiddenRank)}
    <figure class="training-loss">
      <figcaption>${t("Mean corpus cross-entropy by epoch (selected checkpoints)", "语料平均交叉熵随训练轮次变化（部分记录点）")}</figcaption>
      <ol>${lossChart}</ol>
      <p>${t("Each bar starts at zero. The horizontal axis uses equal epoch intervals. Dashed line: empirical infimum", "柱形从零开始，横轴按相同轮次间隔取点。虚线是经验损失下确界")} ${lossFloor.toFixed(6)}. ${t("The bound allows zero probability for unobserved targets. Finite softmax weights always give those tokens positive probability. Longer output-layer optimization can approach the bound in both presets with default decoder settings. The plotted 120-epoch runs stop above it.", "这个下确界允许未观察到的目标概率为零，而有限权重下的 Softmax 始终为它们分配正概率。在默认解码器设置下，继续优化两个预设的输出层都可在数值上接近下确界。图中的 120 轮训练仍与下确界有差距。")}</p>
    </figure>
  </section>`;
}

function page() {
  const index = chineseChapters.findIndex(([id]) => "#" + id === location.hash);
  return index < 0 ? 0 : index;
}
function renderLab(keepControls = false) {
  const [id] = chineseChapters[page()];
  const sequence = examples[example];
  const ids = sequence.slice(0,-1);
  const tokens = labels(ids);
  const causal = settings.causal || ["pipeline", "loss", "gradient", "generation"].includes(id);
  const model = forward(ids, { ...settings, causal });
  const block = model.blocks[layer];
  const trace = block.traces[head];
  const selected = id === "generation" ? generationQuery : query;
  $("tokens").hidden = id === "cost";
  $("tokens").setAttribute("aria-label", id === "generation"
    ? t("Choose the last token of the prefix", "选择前缀的最后一个 token")
    : t("Choose a query token", "选择查询 token"));
  $("tokens").innerHTML = tokens.map((token,i) => `<button type="button" data-token="${i}" aria-pressed="${i===selected}">${i+1} · ${esc(token)}</button>`).join("");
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
      view = settings.position === "rope" ? table(t("Rotated Q̂, layer 1, head 1", "第一层、第一个头旋转后的 Q̂"),model.blocks[0].traces[0].query,tokens,[],false,query)
        : table(t("Input vectors X", "进入模型的向量 X"),model.input,tokens,[],false,query);
      break;
    case "projections":
      controls.push(layerControl,headControl,positionControl);
      view = table(t("Pre-RoPE linear projection Q", "线性投影 Q（旋转前）"),trace.projectedQuery,tokens,[],false,query)
        + table(t("Pre-RoPE linear projection K", "线性投影 K（旋转前）"),trace.projectedKey,tokens,[],false,query);
      if (settings.position === "rope") {
        view += table(t("Used by attention: Q̂ after RoPE", "注意力使用的 Q̂（RoPE 旋转后）"),trace.query,tokens,[],false,query)
          + table(t("Used by attention: K̂ after RoPE", "注意力使用的 K̂（RoPE 旋转后）"),trace.key,tokens,[],false,query);
      }
      view += table(t("Linear projection V used by attention", "注意力使用的线性投影 V"),trace.value,tokens,[],false,query);
      break;
    case "attention":
    case "mask": {
      controls.push(layerControl,headControl,maskControl,select("scale",t("Dot-product scaling", "点积缩放"),[[true,"÷ √dₕ"],[false,t("Off", "关闭")]],settings.scale),numeric("attentionTemperature",t("Attention temperature", "注意力温度"),settings.attentionTemperature,.1,5,.1));
      const scoreFormula = settings.scale ? "S = Q̂K̂ᵀ / √dₕ" : "S = Q̂K̂ᵀ";
      const positionFormula = settings.position === "rope" ? "Q̂ᵢ = RᵢQᵢ, K̂ⱼ = RⱼKⱼ" : "Q̂ = Q, K̂ = K";
      const maskFormula = settings.causal ? "Mᵢⱼ = 0 (j ≤ i), −∞ (j > i)    exp(−∞) = 0" : "Mᵢⱼ = 0";
      const attentionFormula = "A = softmax_row((S + M) / τ_att)    O = AV";
      $("equation").textContent = [positionFormula,scoreFormula,id === "mask" ? maskFormula : "",attentionFormula].filter(Boolean).join("\n");
      view = table(t("Scores S + M before dividing by attention temperature τ_att", "除以注意力温度 τ_att 之前的分数 S + M"),trace.masked,tokens,tokens,false,query)
        + table(t("Attention weights A after row-wise Softmax", "逐行 Softmax 后的注意力权重 A"),trace.attention,tokens,tokens,true,query)
        + stats([[t("Sum of selected row", "所选行权重之和"),pretty(trace.attention[query].reduce((a,b)=>a+b,0))]])
        + table(t("Weighted result AV for the selected query", "所选查询的加权结果 AV"),[trace.mixed[query]],[tokens[query]]);
      break;
    }
    case "heads":
      controls.push(layerControl);
      view = block.traces.map((headTrace,i) => table(t(`Head ${i+1} weights`, `头 ${i+1} 的权重`),headTrace.attention,tokens,tokens,true,query)).join("")
        + table(t("Concatenated heads", "拼接各头"),block.combined,tokens,[],false,query) + table(t("Attention output O_multi after projection", "输出投影后的多头注意力结果 O_multi"),block.projected,tokens,[],false,query);
      break;
    case "norm":
      controls.push(layerControl,select("norm",t("Normalization", "归一化"),[["rms","RMSNorm"],["layer","LayerNorm"]],settings.norm));
      view = table(t("Residual path at the selected position", "所选位置的残差路径"),[block.x[query],block.normalized[query],block.projected[query],block.residual[query],block.ffnInput[query],block.ffn[query],block.next[query]],["X","Norm(X)","MHA(Norm(X))","R = X + MHA(Norm(X))","Norm(R)","FFN(Norm(R))","Y = R + FFN(Norm(R))"]);
      break;
    case "ffn": {
      controls.push(layerControl,select("activation",t("Feed-forward activation", "前馈形式"),[["swiglu","SwiGLU"],["relu","ReLU"]],settings.activation));
      const swiglu = settings.activation === "swiglu";
      const vectors = swiglu ? [block.gate[query],block.up[query],block.nonlinear[query],block.activated[query]] : [block.gate[query],block.activated[query]];
      const names = swiglu ? ["X̃Wg","X̃Wu","SiLU(X̃Wg)","SiLU(X̃Wg) ⊙ (X̃Wu)"] : ["X̃Wg","max(0, X̃Wg)"];
      view = table(t("Hidden features at the selected position", "所选位置的隐层"),vectors,names)
        + table(t("FFN projected to the model dimension by Wd", "用 Wd 投影回模型维度"),[block.ffn[query]],[tokens[query]]);
      break;
    }
    case "loss":
    case "gradient": {
      const training = trainingTrace(sequence,settings,rate);
      if (id === "loss") {
        const causal = forward(ids,{...settings,causal:true});
        const target = training.targets[query];
        const p = causal.probabilities[query];
        view = stats([[t("Actual next token in the example", "示例中的真实下一 token"),tokenLabel(target)],[t("Probability of the actual next token", "真实下一 token 的预测概率"),percent(p[target])],[t("This position’s loss −ln p(target)", "此位置的损失 −ln p(目标)"),pretty(training.losses[query])],[t("Sequence perplexity", "序列困惑度"),pretty(Math.exp(training.loss))]])
          + t("<p>The highlighted bar is the target used in the cross-entropy calculation.</p>", "<p>高亮条是真实目标，交叉熵取它的负对数概率。</p>") + bars(p,target);
      } else {
        controls.push(numeric("rate",t("SGD learning rate", "SGD 学习率"),rate,0,1,.01));
        view = stats([[t("Mean loss before update", "更新前平均损失"),pretty(training.loss)],[t("After one temporary step on WU", "WU 临时更新一步后"),pretty(training.updatedLoss)],[t("∂L/∂WU₁,₁ (analytic)", "∂L/∂WU₁,₁（解析）"),training.grad[0][0].toFixed(6)],[t("Central difference check", "中心差分校验"),training.numeric.toFixed(6)]])
          + t("<p>The comparison uses the same sequence before and after the step. The embeddings and decoder stay frozen.</p>", "<p>训练前后用同一条序列计算损失，嵌入和解码器参数固定。</p>") + table(t("Logit gradients for this position (before sequence averaging)", "选中位置的 logits 梯度（求序列平均前）"),[training.errors[query]],[tokens[query]],labels(vocab.map((_, i) => i)));
      }
      break;
    }
    case "generation": {
      controls.push(numeric("generationTemperature",t("Sampling temperature", "采样温度"),settings.generationTemperature,.1,5,.1),numeric("topK",t("Candidate count k", "候选数量 k"),settings.topK,1,vocab.length,1));
      const prefix = ids.slice(0, generationQuery + 1);
      const target = sequence[generationQuery + 1];
      const p = nextDistribution(prefix,settings);
      const greedy = p.indexOf(Math.max(...p));
      view = stats([[t("Current prefix", "当前前缀"),labels(prefix).join(" · ")],[t("Actual next token in the example", "示例中的真实下一 token"),tokenLabel(target)],[t("Greedy choice before training", "训练前的贪心选择"),tokenLabel(greedy)],[t("Retained candidates", "保留候选数"),p.filter(value => value > 0).length]])
        + t("<p>The bars show a single-step distribution from the untrained teaching weights. The highlighted bar is the greedy choice.</p>", "<p>概率条展示未经训练的教学权重对当前前缀的一步预测。高亮条是贪心选择。</p>")
        + bars(p,greedy) + compareTraining(prefix,target,settings);
      break;
    }
    case "cost": {
      controls.push(numeric("context",t("Context length T", "上下文长度 T"),context,1,131072,1),select("cacheHeads",t("KV heads", "KV 头数"),costKvChoices,cacheHeads));
      const elements = 2 * 32 * cacheHeads * context * 128;
      view = t("<p>32 layers, 32 query heads, 128 dimensions per head, batch size one, and 2 bytes per cached element. Dense counts include masked entries. One decoding step includes the current token.</p>", "<p>32 层、32 个查询头、每头 128 维、批次 1，缓存每元素 2 字节。密集分数计数包含被掩码挡住的格子，单步计数包含当前 token。</p>")
        + stats([[t("Dense attention scores per layer", "每层密集注意力分数数目"),(costQueryHeads*context**2).toLocaleString(language)],[t("Scores per layer for one decoding step", "单步解码每层分数数目"),(costQueryHeads*context).toLocaleString(language)],[t("KV cache across all layers", "全部层的 KV 缓存"),(elements*2/2**20).toLocaleString(language,{maximumFractionDigits:6})+" MiB"]]);
      break;
    }
    default: {
      const probabilities = model.probabilities[query];
      const target = sequence[query + 1];
      const topPrediction = probabilities.indexOf(Math.max(...probabilities));
      const prefix = ids.slice(0, query + 1);
      view = stats([[t("Sequence length T", "序列长度 T"),ids.length],[t("Model dimension d", "模型维度 d"),dimensions.model],[t("Attention heads per layer h", "每层注意力头 h"),dimensions.heads],[t("Head dimension dₕ", "每头维度 dₕ"),dimensions.head]])
        + stats([[t("Current causal prefix", "当前因果前缀"),labels(prefix).join(" · ")],[t("Actual next token in the example", "示例中的真实下一 token"),tokenLabel(target)],[t("Top prediction", "概率最高的预测"),tokenLabel(topPrediction)]])
        + table(t("Vectors at the selected position", "所选位置的向量"),[model.input[query],model.blocks[0].next[query],model.blocks.at(-1).next[query],model.final[query]],[t("Input X", "输入 X"),t("After the first block", "第一层后"),t("Before final normalization", "最终归一化前"),t("H after final normalization", "最终归一化后的 H")])
        + t("<p>Next-token prediction p (Softmax of the vocabulary scores Z). The highlighted bar marks the actual next token in the example.</p>", "<p>下一 token 的预测分布 p（对词表分数 Z 做 Softmax）。高亮条标出示例中的真实下一 token。</p>")
        + bars(probabilities,target)
        + compareTraining(prefix,target,{...settings,generationTemperature:1,topK:vocab.length});
      break;
    }
  }
  if (!keepControls) $("controls").innerHTML = controls.join("");
  const showVisibility = ["projections", "heads", "norm", "ffn"].includes(id);
  $("decoder-visibility").hidden = !showVisibility;
  if (showVisibility) {
    const mode = causal ? t("Causal", "因果") : t("Bidirectional", "双向");
    $("decoder-visibility").textContent = t(`Current attention visibility · ${mode}`, `当前注意力可见范围 · ${mode}`);
  }
  $("visual").innerHTML = view;
  $("map-drawing").dataset.preset = settings.preset;
  const found = renderMap($("map-drawing"), mapView, id, { ...settings, causal }, courseChapters());
  for (const button of $("map-views").children) button.setAttribute("aria-pressed", button.dataset.map === mapView);
  const mapDescription = mapView === "course" ? t("The model this course computes. Numbers match the chapters. Select a part to open it.", "本课实际计算的模型。编号对应章节，点击部件可跳转。")
    : !found && id !== "pipeline" ? t("The paper's figure does not draw this topic. Open Course Model to see where it fits.", "论文的图没有画出本章内容，请切换到“本课模型”查看它的位置。")
    : t("Read from bottom to top. Numbers match the chapters. The course computes a decoder only, without the encoder or cross-attention, and normalizes before each sublayer.", "从下往上看，编号对应章节。本课只计算解码器，没有编码器和交叉注意力，并在每个子层之前做归一化。");
  $("map-note").textContent = mapDescription + " " + t("Active course preset", "当前课程预设") + " · " + presetLabel(settings.preset);
}

function renderPage() {
  const chapters = courseChapters();
  $("preset").innerHTML = Object.keys(initializationPresets).map(preset => option(preset,presetLabel(preset),settings.preset)).join("");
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
$("preset").addEventListener("change",event => { settings.preset = event.target.value; renderLab(true); });
$("example").addEventListener("change",event => { example = Number(event.target.value); renderLab(true); });
$("tokens").addEventListener("click",event => {
  const button = event.target.closest("[data-token]");
  if (!button) return;
  const selected = Number(button.dataset.token);
  if (chineseChapters[page()][0] === "generation") generationQuery = selected;
  else query = selected;
  renderLab(true);
  $("tokens").querySelector(`[data-token="${selected}"]`).focus();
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
