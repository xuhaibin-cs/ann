import { t } from "../core/language.js";
import { paperDrawing } from "./transformer-paper.js";

// Draws the decoder this course computes. Each part links to its chapter, and `also`
// lists other chapters that should light it up.
const X = 62, W = 190, MID = X + W / 2, STEP = 36, H = 25;
const line = (d, className = "", chapters = "") => `<path class="wire ${className}" data-chapters="${chapters}" d="${d}"/>`;

function parts({ position, norm, activation, causal, scale, attentionTemperature }) {
  const normName = norm === "rms" ? "RMSNorm" : "LayerNorm";
  const absolute = position === "absolute";
  const scoreLabel = scale ? t("Scores Q̂K̂ᵀ/√dₕ", "分数 Q̂K̂ᵀ/√dₕ") : t("Scores Q̂K̂ᵀ", "分数 Q̂K̂ᵀ");
  const attentionLabel = attentionTemperature === 1
    ? t("Softmax → A, then AV", "Softmax → A，再算 AV")
    : t("÷ τ_att → Softmax → AV", "÷ τ_att → Softmax → AV");
  return [
    { chapter: "embedding", name: t("Token IDs", "Token 编号"), shape: "T", plain: true },
    { chapter: "embedding", name: t("Embedding lookup E", "嵌入查表 E"), shape: "T×d" },
    ...(position === "rope" ? [] : [{ chapter: "position", name: absolute ? t("+ Sinusoids", "+ 正弦位置编码") : t("No position encoding", "无位置编码"), shape: absolute ? "T×d" : "", off: !absolute }]),
    { chapter: "norm", name: normName, shape: "T×d", mark: "block" },
    { chapter: "projections", name: t("Q, K, V projections", "Q、K、V 投影"), shape: "T×dₕ", mark: "heads", also: "heads" },
    { chapter: "position", name: position === "rope" ? t("RoPE → Q̂, K̂", "RoPE → Q̂、K̂") : "Q̂ = Q, K̂ = K", shape: "T×dₕ" },
    { chapter: "attention", name: scoreLabel, shape: "T×T", also: "cost" },
    { chapter: "mask", name: causal ? t("Causal mask + M", "因果掩码 + M") : t("No mask (bidirectional)", "无掩码（双向）"), shape: "T×T", off: !causal },
    { chapter: "attention", name: attentionLabel, shape: "T×dₕ", mark: "headsEnd" },
    { chapter: "heads", name: t("Concat heads · WO", "拼接各头 · WO"), shape: "T×d" },
    { chapter: "norm", add: true, name: t("Add residual", "残差相加") },
    { chapter: "norm", name: normName, shape: "T×d" },
    { chapter: "ffn", name: `FFN · ${activation === "relu" ? "ReLU" : "SwiGLU"}`, shape: "T×d" },
    { chapter: "norm", add: true, name: t("Add residual", "残差相加"), mark: "blockEnd" },
    { chapter: "norm", name: t("Final norm → H", "最终归一化 → H"), shape: "T×d" },
    { chapter: "loss", name: t("Output projection WU", "输出投影 WU"), shape: "T×V", also: "gradient" },
    { chapter: "loss", name: t("Softmax → p", "Softmax → p"), shape: "T×V", also: "generation" },
  ];
}

function courseDrawing(number, settings, chapters) {
  const label = id => chapters.find(([key]) => key === id)[1];
  const link = (id, also, name, body) => `<a href="#${id}" data-chapters="${id} ${also ?? ""}" aria-label="${name}. ${number(id)} ${label(id)}">${body}</a>`;
  const list = parts(settings);
  const at = {};
  const adds = [];
  let y = 6;
  const nodes = [];
  const wires = [];
  list.forEach((part, i) => {
    if (part.mark === "block") y += 20;
    if (part.mark === "heads") y += 13;
    if (list[i - 1]?.mark === "headsEnd") y += 6;
    if (list[i - 1]?.mark === "blockEnd") y += 9;
    const top = y, middle = y + H / 2;
    if (part.mark) at[part.mark] = { top, bottom: top + H };
    if (i) wires.push(line(`M${MID} ${nodes.bottom}V${part.add ? middle - 9 : top}`, "flow"));
    if (part.add) {
      adds.push(middle);
      nodes.push(link(part.chapter, part.also, part.name, `<circle cx="${MID}" cy="${middle}" r="9"/><path class="plus" d="M${MID - 4} ${middle}h8M${MID} ${middle - 4}v8"/><text class="side" x="${MID + 16}" y="${middle + 4}">${part.name}</text>`));
      nodes.bottom = middle + 9;
    } else {
      nodes.push(link(part.chapter, part.also, part.name, `<rect class="${part.off ? "off" : ""}" x="${X}" y="${top}" width="${W}" height="${H}" rx="5"/><text class="number" x="${X + 8}" y="${middle + 4}">${number(part.chapter)}</text><text x="${X + 27}" y="${middle + 4}">${part.name}</text><text class="shape" x="${X + W - 7}" y="${middle + 4}">${part.shape}</text>`));
      nodes.bottom = top + H;
    }
    if (part.mark === "heads") at.cache = middle;
    y += STEP;
  });
  // Residual paths leave the main line before each sublayer and rejoin at its sum.
  const blockTop = at.block.top - 6;
  const second = adds[0] + 9 + 5;
  wires.push(line(`M${MID} ${blockTop}H48V${adds[0]}H${MID - 9}`, "skip", "norm"), line(`M${MID} ${second}H48V${adds[1]}H${MID - 9}`, "skip", "norm"));

  const end = nodes.bottom + 14;
  const half = W / 2 - 5;
  const small = (x, id, name, also) => link(id, also, name, `<rect x="${x}" y="${end}" width="${half}" height="${H}" rx="5"/><text class="number" x="${x + 7}" y="${end + 16.5}">${number(id)}</text><text x="${x + 25}" y="${end + 16.5}">${name}</text>`);
  nodes.push(small(X, "loss", t("Loss", "损失"), "gradient"), small(X + half + 10, "generation", t("Sample", "采样")));
  wires.push(line(`M${MID} ${end - 14}v7H${X + half / 2}V${end}`, "flow"), line(`M${MID} ${end - 14}v7H${X + W - half / 2}V${end}`, "flow"));

  const cache = `<rect class="off" x="261" y="${at.cache - H / 2}" width="62" height="${H}" rx="5"/><text class="number" x="267" y="${at.cache + 4}">${number("cost")}</text><text x="284" y="${at.cache + 4}">${t("Cache", "缓存")}</text>`;
  nodes.push(link("cost", "", t("KV cache, not used by this model", "KV 缓存，本模型未使用"), cache));
  wires.push(line(`M${X + W} ${at.cache}H261`, "dashed", "cost"));

  const top = 6 + H / 2, low = end + H / 2;
  const back = link("gradient", "", t("Full-model backpropagation path (conceptual)", "全模型反向传播路径示意"), `<path class="wire hit" d="M${X} ${low}H18V${top + STEP}H${X}"/><path class="wire dashed" marker-end="url(#map-arrow)" d="M${X} ${low}H18V${top + STEP}H${X - 3}"/><text class="side turned" transform="translate(12 ${(top + low) / 2}) rotate(-90)">${number("gradient")} ${t("Backpropagation (concept)", "反向传播示意")}</text>`);
  const loop = link("generation", "", t("Append the sampled token and predict again", "把采样的 token 接到末尾，再次预测"), `<path class="wire hit" d="M${X + W} ${low}H334V${top}H${X + W}"/><path class="wire dashed" marker-end="url(#map-arrow)" d="M${X + W} ${low}H334V${top}H${X + W + 3}"/><text class="side turned" transform="translate(346 ${(top + low) / 2}) rotate(-90)">${number("generation")} ${t("Append the new token", "接上新 token")}</text>`);
  const frame = (x, from, to, width, text, id) => `<g class="frame" data-chapters="${id}"><rect x="${x}" y="${from}" width="${width}" height="${to - from}" rx="8"/><text class="side" x="${x + width - 7}" y="${from + 12}" text-anchor="end">${text}</text></g>`;

  return `<svg viewBox="0 0 352 ${end + H + 6}" role="group" aria-label="${t("Structure of the course model", "课程模型的结构")}">
    <defs><marker id="map-arrow" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L6 3L0 6z" fill="context-stroke"/></marker></defs>
    ${frame(34, at.block.top - 20, at.blockEnd.bottom + 5, 292, t("Decoder block × 2", "解码器层 × 2"), "")}
    ${frame(55, at.heads.top - 15, at.headsEnd.bottom + 5, 204, t("× 2 heads", "× 2 个头"), "heads")}
    ${wires.join("")}${back}${loop}${nodes.join("")}</svg>`;
}

// Draw the paper's architecture or the course model, then light up the current chapter.
export function renderMap(host, view, chapter, settings, chapters) {
  const number = id => String(chapters.findIndex(([key]) => key === id) + 1).padStart(2, "0");
  const focused = host.contains(document.activeElement) ? document.activeElement.getAttribute("href") : null;
  host.innerHTML = view === "paper" ? paperDrawing(number) : courseDrawing(number, settings, chapters);
  let found = false;
  for (const node of host.querySelectorAll("[data-chapters]")) {
    const on = node.dataset.chapters.split(" ").includes(chapter);
    node.classList.toggle("on", on);
    found ||= on;
  }
  if (focused) host.querySelector(`a[href="${focused}"]`)?.focus({ preventScroll: true });
  return found;
}
