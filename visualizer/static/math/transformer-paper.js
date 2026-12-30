import { t } from "../core/language.js";

// The encoder-decoder of "Attention Is All You Need", drawn like its Figure 1 and read
// from bottom to top. Every label links to the chapter that explains it.
const WIDTH = 112;
const ENCODER = 44, DECODER = 206;
const wire = (d, chapters = "", arrow = true) => `<path class="wire" data-chapters="${chapters}" ${arrow ? 'marker-end="url(#map-arrow)"' : ""} d="${d}"/>`;

export function paperDrawing(number) {
  const row = (chapter, text, x, y, height, width) => `<a href="#${chapter}" data-chapters="${chapter}" aria-label="${text}. ${number(chapter)}"><rect class="hit" x="${x}" y="${y}" width="${width}" height="${height}"/><text class="number" x="${x + 8}" y="${y + height / 2 + 4}">${number(chapter)}</text><text x="${x + 26}" y="${y + height / 2 + 4}">${text}</text></a>`;
  const box = (kind, x, y, rows, also = "", width = WIDTH) => {
    const inner = rows.length > 1 ? 15 : 22;
    const height = rows.length * inner + (rows.length > 1 ? 6 : 0);
    const top = y + (height - rows.length * inner) / 2;
    return `<g class="box ${kind}" data-chapters="${rows.map(([chapter]) => chapter).join(" ")} ${also}"><rect x="${x}" y="${y}" width="${width}" height="${height}" rx="5"/>${rows.map(([chapter, text], i) => row(chapter, text, x, top + i * inner, inner, width)).join("")}</g>`;
  };
  const label = (chapter, text, x, y, also = "") => `<a href="#${chapter}" data-chapters="${chapter} ${also}" aria-label="${text}. ${number(chapter)}"><text class="middle" x="${x}" y="${y}"><tspan class="number">${number(chapter)}</tspan> ${text}</text></a>`;
  const norm = [["norm", t("Add & Norm", "相加与归一化").replace("&", "&amp;")]];
  const ffn = [["ffn", t("Feed Forward", "前馈网络")]];
  const attention = [["heads", t("Multi-Head", "多头")], ["attention", t("Attention", "注意力")]];
  const masked = [["mask", t("Masked", "掩码")], ...attention];
  const sum = (x) => `<circle cx="${x}" cy="428" r="9"/><path class="plus" d="M${x - 4} 428h8M${x} 424v8"/>`;
  const a = ENCODER + WIDTH / 2, b = DECODER + WIDTH / 2;
  const left = ENCODER - 9, right = DECODER + WIDTH + 8;

  return `<svg viewBox="0 0 354 516" role="group" aria-label="${t("Encoder-decoder Transformer, after Figure 1 of Attention Is All You Need", "编码器与解码器组成的 Transformer，参照论文图 1")}">
    <defs><marker id="map-arrow" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L6 3L0 6z" fill="context-stroke"/></marker></defs>
    <g class="frame"><rect x="27" y="214" width="138" height="194" rx="10"/><rect x="196" y="100" width="138" height="308" rx="10"/></g>
    <text class="side middle" x="13" y="315">N×</text><text class="side middle" x="345" y="258">N×</text>
    <text class="side" x="27" y="196">${t("Encoder", "编码器")}</text><text class="side end" x="189" y="114">${t("Decoder", "解码器")}</text>

    ${wire(`M${a} 452V437`)}${wire(`M${a} 419V374`)}${wire(`M${a} 388H${a - 30}V374`, "projections")}${wire(`M${a} 388H${a + 30}V374`, "projections")}
    ${wire(`M${a} 338V330`)}${wire(`M${a} 308V278`)}${wire(`M${a} 256V248`)}
    ${wire(`M${a} 400H${left}V319H${ENCODER}`, "norm")}${wire(`M${a} 298H${left}V237H${ENCODER}`, "norm")}
    ${wire(`M${a} 226V204H181V274H${b}V260`, "mask projections")}${wire(`M${b - 30} 274V260`, "mask projections")}

    ${wire(`M${b} 452V437`)}${wire(`M${b} 419V371`)}${wire(`M${b} 388H${b - 30}V371`, "projections")}${wire(`M${b} 388H${b + 30}V371`, "projections")}
    ${wire(`M${b} 320V312`)}${wire(`M${b} 290V283H${b + 30}V260`, "projections")}${wire(`M${b} 224V216`)}${wire(`M${b} 194V164`)}${wire(`M${b} 142V134`)}${wire(`M${b} 112V84`)}${wire(`M${b} 62V48`)}${wire(`M${b} 26V18`)}
    ${wire(`M${b} 400H${right}V301H${DECODER + WIDTH}`, "norm")}${wire(`M${b + 30} 283H${right}V205H${DECODER + WIDTH}`, "norm")}${wire(`M${b} 184H${right}V123H${DECODER + WIDTH}`, "norm")}

    ${box("norm", ENCODER, 226, norm)}${box("ffn", ENCODER, 256, ffn)}${box("norm", ENCODER, 308, norm)}${box("attention", ENCODER, 338, attention, "projections")}
    ${box("softmax", DECODER, 26, [["loss", "Softmax"]], "generation")}${box("linear", DECODER, 62, [["loss", t("Linear", "线性层")]])}
    ${box("norm", DECODER, 112, norm)}${box("ffn", DECODER, 142, ffn)}${box("norm", DECODER, 194, norm)}${box("attention", DECODER, 224, attention, "projections mask")}${box("norm", DECODER, 290, norm)}${box("attention", DECODER, 320, masked, "projections")}

    <a href="#projections" data-chapters="projections mask" aria-label="${t("Keys and values from the encoder", "来自编码器的键和值")}. ${number("projections")}"><rect class="hit" x="160" y="222" width="46" height="34"/><text class="end" x="189" y="198"><tspan class="number">${number("projections")}</tspan> K, V</text></a>
    <a href="#projections" data-chapters="projections" aria-label="${t("Queries from the decoder", "来自解码器的查询")}. ${number("projections")}"><text x="${b + 34}" y="279">Q</text></a>

    <g class="box position" data-chapters="position">${sum(a)}${sum(b)}${wire(`M138 428H${a + 9}`, "position")}${wire(`M222 428H${b - 9}`, "position")}
      <a href="#position" data-chapters="position" aria-label="${t("Positional encoding", "位置编码")}. ${number("position")}"><rect class="hit" x="140" y="410" width="80" height="34"/><text class="middle" x="180" y="425"><tspan class="number">${number("position")}</tspan> ${t("Positional", "位置")}</text><text class="middle" x="180" y="438">${t("Encoding", "编码")}</text></a></g>
    ${box("embedding", a - 68, 452, [["embedding", t("Input Embedding", "输入嵌入")]], "", 136)}${box("embedding", b - 68, 452, [["embedding", t("Output Embedding", "输出嵌入")]], "", 136)}
    ${wire(`M${a} 490V474`)}${wire(`M${b} 490V474`)}
    <text class="middle" x="${a}" y="503">${t("Inputs", "输入")}</text>${label("generation", t("Outputs (shifted right)", "输出（右移一位）"), b, 503, "loss")}
    ${label("loss", t("Output Probabilities", "输出概率"), b, 12, "generation")}</svg>`;
}
