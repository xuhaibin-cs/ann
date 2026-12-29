import { t } from "../core/language.js";
import { displayToken, fmtShape } from "../core/format.js";
import { drawMatrix } from "./canvas.js";

export function renderTransformer(els, snapshot, forward) {
  renderStructure(els, snapshot, forward);
  renderSelectors(els, forward);
  renderTokens(els, forward);
  renderProbabilities(els, forward);
  renderAttention(els, forward);
  renderMask(els, forward);
}

export function renderAttention(els, forward) {
  if (!forward) return;
  const layer = Number(els.layerSelect.value || 0);
  const head = Number(els.headSelect.value || 0);
  const matrix = forward.attentions?.[layer]?.[0]?.[head] || [];
  drawMatrix(els.attentionCanvas, matrix, {
    labels: forward.tokens,
    color: [15, 118, 110],
    empty: t("Run Inspect to see attention", "点击「查看内部状态」以显示注意力"),
  });
}

function renderStructure(els, snapshot, forward) {
  const c = snapshot.config;
  const shapes = forward.shapes;
  const nodes = [
    [t("Token Embedding", "Token 嵌入"), t(`vocab ${c.vocab_size} -> ${c.embed_dim}`, `词表 ${c.vocab_size} → ${c.embed_dim}`)],
    [t("Position Embedding", "位置嵌入"), t(`context ${c.context_length}, dim ${c.embed_dim}`, `上下文 ${c.context_length}，维度 ${c.embed_dim}`)],
    [t("Transformer Block 0", "Transformer 第 0 层"), t(`heads ${c.num_heads}, ff ${c.ff_dim}, shape ${fmtShape(shapes.block_0)}`, `注意力头 ${c.num_heads}，前馈维度 ${c.ff_dim}，形状 ${fmtShape(shapes.block_0)}`)],
    [t("Final LayerNorm", "最终 LayerNorm"), t(`features ${c.embed_dim}`, `特征数 ${c.embed_dim}`)],
    [t("LM Head", "语言模型输出层"), t(`${c.embed_dim} -> vocab ${c.vocab_size}, logits ${fmtShape(shapes.logits)}`, `${c.embed_dim} → 词表 ${c.vocab_size}，logits 形状 ${fmtShape(shapes.logits)}`)],
  ];
  els.structure.innerHTML = nodes
    .map(([title, detail]) => `<div class="node"><strong>${title}</strong><span>${detail}</span></div>`)
    .join("");
}

function renderSelectors(els, forward) {
  const attentions = forward.attentions || [];
  const oldLayer = els.layerSelect.value || "0";
  const oldHead = els.headSelect.value || "0";
  els.layerSelect.innerHTML = attentions.map((_, i) => `<option value="${i}">L${i}</option>`).join("");
  const layer = Math.min(Number(oldLayer), Math.max(attentions.length - 1, 0));
  els.layerSelect.value = String(layer);
  const headCount = attentions[layer]?.[0]?.length || 0;
  els.headSelect.innerHTML = Array.from({ length: headCount }, (_, i) => `<option value="${i}">H${i}</option>`).join("");
  els.headSelect.value = String(Math.min(Number(oldHead), Math.max(headCount - 1, 0)));
}

function renderTokens(els, forward) {
  els.tokens.innerHTML = forward.tokens
    .map((token, i) => `<span class="token" title="${t("Index", "索引")} ${i}">${displayToken(token)}</span>`)
    .join("");
}

function renderProbabilities(els, forward) {
  els.probabilities.innerHTML = forward.topTokens
    .map((item) => {
      const percent = item.probability * 100;
      return `<div class="prob-row">
        <span class="prob-token">${displayToken(item.token)}</span>
        <span class="bar"><span style="width:${percent}%"></span></span>
        <span>${percent.toFixed(1)}%</span>
      </div>`;
    })
    .join("");
}

function renderMask(els, forward) {
  drawMatrix(els.maskCanvas, forward.causalMask || [], {
    color: [180, 83, 9],
    empty: t("No mask", "无掩码"),
    compact: true,
  });
}
