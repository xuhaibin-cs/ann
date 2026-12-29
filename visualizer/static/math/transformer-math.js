export const vocab = ["<起始>", "我", "学习", "注意力", "数学", "喜欢", "模型", "<结束>"];
export const examples = [[0, 1, 2, 4, 7], [0, 1, 5, 3, 7], [0, 1, 2, 6, 7]];
export const dimensions = { model: 8, heads: 2, head: 4, hidden: 12, layers: 2 };
const { model, heads, head, hidden, layers } = dimensions;
const matrix = (rows, cols, fn) => Array.from({ length: rows }, (_, i) => Array.from({ length: cols }, (_, j) => fn(i, j)));
const weights = (rows, cols, seed) => matrix(rows, cols, (i, j) => Math.sin((i + 1) * 2.17 + (j + 1) ** 2 * 1.21 + seed) * 0.65);
const dot = (a, b) => a.reduce((sum, x, j) => sum + x * b[j], 0);
const mul = (a, b) => matrix(a.length, b[0].length, (i, j) => a[i].reduce((sum, x, k) => sum + x * b[k][j], 0));
const add = (a, b) => matrix(a.length, a[0].length, (i, j) => a[i][j] + b[i][j]);
const mean = (row) => row.reduce((sum, x) => sum + x, 0) / row.length;
const rms = (row) => Math.sqrt(mean(row.map(x => x * x)));
const embedding = weights(vocab.length, model, 7);
const output = weights(model, vocab.length, 21);
const parameters = Array.from({ length: layers }, (_, i) => ({
  q: weights(model, model, 1 + i), k: weights(model, model, 5 + i),
  v: weights(model, model, 10 + i), o: weights(model, model, 15 + i),
  gate: weights(model, hidden, 4 + i), up: weights(model, hidden, 8 + i),
  down: weights(hidden, model, 12 + i),
}));

export function softmax(logits) {
  const max = Math.max(...logits);
  const exp = logits.map(x => Math.exp(x - max));
  const sum = exp.reduce((a, b) => a + b, 0);
  return exp.map(x => x / sum);
}

export function logSumExp(logits) {
  const max = Math.max(...logits);
  return max + Math.log(logits.reduce((sum, x) => sum + Math.exp(x - max), 0));
}

function norm(x, mode) {
  return x.map(row => {
    const center = mode === "layer" ? mean(row) : 0;
    const residual = row.map(v => v - center);
    const scale = Math.sqrt(rms(residual) ** 2 + 1e-5);
    return residual.map(v => v / scale);
  });
}

function position(row, index, base, rotate) {
  return row.map((x, j) => {
    const theta = index / base ** (2 * Math.floor(j / 2) / row.length);
    if (!rotate) return j % 2 ? Math.cos(theta) : Math.sin(theta);
    return j % 2 ? row[j - 1] * Math.sin(theta) + x * Math.cos(theta)
                 : x * Math.cos(theta) - row[j + 1] * Math.sin(theta);
  });
}

function block(x, w, options) {
  const normalized = norm(x, options.norm);
  const q = mul(normalized, w.q), k = mul(normalized, w.k), v = mul(normalized, w.v);
  const traces = Array.from({ length: heads }, (_, h) => {
    const split = rows => rows.map(row => row.slice(h * head, (h + 1) * head));
    const rotate = rows => options.position === "rope" ? rows.map((row, i) => position(row, i, options.base, true)) : rows;
    const query = rotate(split(q)), key = rotate(split(k)), value = split(v);
    const scores = matrix(x.length, x.length, (i, j) => dot(query[i], key[j]) / (options.scale ? Math.sqrt(head) : 1));
    const masked = matrix(x.length, x.length, (i, j) => options.causal && j > i ? -Infinity : scores[i][j]);
    const attention = masked.map(row => softmax(row.map(s => s / options.attentionTemperature)));
    return { query, key, value, scores, masked, attention, mixed: mul(attention, value) };
  });
  const combined = x.map((_, i) => traces.flatMap(t => t.mixed[i]));
  const projected = mul(combined, w.o);
  const residual = add(x, projected);
  const ffnInput = norm(residual, options.norm);
  const gate = mul(ffnInput, w.gate), up = mul(ffnInput, w.up);
  const activated = matrix(x.length, hidden, (i, j) => {
    const g = gate[i][j];
    return options.activation === "swiglu" ? g / (1 + Math.exp(-g)) * up[i][j] : Math.max(0, g);
  });
  const ffn = mul(activated, w.down);
  return { x, normalized, traces, combined, projected, residual, ffnInput, gate, up, activated, ffn, next: add(residual, ffn) };
}

export const defaults = {
  norm: "rms", position: "rope", base: 10000, causal: true, scale: true,
  attentionTemperature: 1, activation: "swiglu", generationTemperature: 1, topK: vocab.length,
};

export function forward(ids, settings = {}) {
  const options = { ...defaults, ...settings };
  const embedded = ids.map(id => embedding[id]);
  const positional = ids.map((_, i) => position(Array(model).fill(0), i, options.base, false));
  const input = options.position === "absolute" ? add(embedded, positional) : embedded;
  const blocks = [];
  let x = input;
  for (const weights of parameters) {
    const trace = block(x, weights, options);
    blocks.push(trace);
    x = trace.next;
  }
  const final = norm(x, options.norm);
  const logits = mul(final, output);
  return { embedded, positional, input, blocks, final, logits, probabilities: logits.map(softmax) };
}

export function trainingTrace(sequence, settings, rate = 0.12) {
  const { final, logits, probabilities } = forward(sequence.slice(0, -1), { ...settings, causal: true });
  const targets = sequence.slice(1);
  const losses = logits.map((row, i) => logSumExp(row) - row[targets[i]]);
  const errors = matrix(targets.length, vocab.length, (i, j) => probabilities[i][j] - Number(targets[i] === j));
  const grad = matrix(model, vocab.length, (i, j) => mean(final.map((h, t) => h[i] * errors[t][j])));
  const updated = matrix(model, vocab.length, (i, j) => output[i][j] - rate * grad[i][j]);
  const updatedLogits = mul(final, updated);
  const perturbedLoss = delta => mean(logits.map((row, i) => {
    const adjusted = row.map((z, j) => j === 0 ? z + delta * final[i][0] : z);
    return logSumExp(adjusted) - adjusted[targets[i]];
  }));
  const epsilon = 1e-4;
  return { targets, losses, loss: mean(losses), errors, grad, numeric: (perturbedLoss(epsilon) - perturbedLoss(-epsilon)) / (2 * epsilon),
    updatedLoss: mean(updatedLogits.map((row, i) => logSumExp(row) - row[targets[i]])) };
}

export function nextDistribution(ids, settings = {}) {
  const options = { ...defaults, ...settings, causal: true };
  const logits = forward(ids, options).logits.at(-1);
  const top = logits.map((_, i) => i).sort((a, b) => logits[b] - logits[a]).slice(0, options.topK);
  return softmax(logits.map((value, id) => top.includes(id) ? value / options.generationTemperature : -Infinity));
}
