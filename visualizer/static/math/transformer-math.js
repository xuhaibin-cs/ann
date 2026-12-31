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
const uniformLimit = 0.65 * Math.sqrt(3 / 2);

function seededRandom(seed) {
  let state = seed;
  return () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
}

function uniformInitializer(seed) {
  const random = seededRandom(seed);
  return (rows, cols) => matrix(rows, cols, () => (2 * random() - 1) * uniformLimit);
}

function buildWeights(initialize) {
  return {
    embedding: initialize(vocab.length, model, 7),
    output: initialize(model, vocab.length, 21),
    parameters: Array.from({ length: layers }, (_, i) => ({
      q: initialize(model, model, 1 + i), k: initialize(model, model, 5 + i),
      v: initialize(model, model, 10 + i), o: initialize(model, model, 15 + i),
      gate: initialize(model, hidden, 4 + i), up: initialize(model, hidden, 8 + i),
      down: initialize(hidden, model, 12 + i),
    })),
  };
}

export const initializationPresets = Object.freeze({
  "full-rank": Object.freeze({ method: "seeded-uniform", seed: 101 }),
  "low-rank": Object.freeze({ method: "shared-sine", seed: null }),
});

const presetModels = {
  "full-rank": buildWeights(uniformInitializer(initializationPresets["full-rank"].seed)),
  "low-rank": buildWeights(weights),
};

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
    const projectedQuery = split(q), projectedKey = split(k), value = split(v);
    const query = rotate(projectedQuery), key = rotate(projectedKey);
    const scores = matrix(x.length, x.length, (i, j) => dot(query[i], key[j]) / (options.scale ? Math.sqrt(head) : 1));
    const masked = matrix(x.length, x.length, (i, j) => options.causal && j > i ? -Infinity : scores[i][j]);
    const attention = masked.map(row => softmax(row.map(s => s / options.attentionTemperature)));
    return { projectedQuery, projectedKey, query, key, value, scores, masked, attention, mixed: mul(attention, value) };
  });
  const combined = x.map((_, i) => traces.flatMap(t => t.mixed[i]));
  const projected = mul(combined, w.o);
  const residual = add(x, projected);
  const ffnInput = norm(residual, options.norm);
  const gate = mul(ffnInput, w.gate), up = mul(ffnInput, w.up);
  const swiglu = options.activation === "swiglu";
  const nonlinear = gate.map(row => row.map(g => swiglu ? g / (1 + Math.exp(-g)) : Math.max(0, g)));
  const activated = swiglu ? matrix(x.length, hidden, (i, j) => nonlinear[i][j] * up[i][j]) : nonlinear;
  const ffn = mul(activated, w.down);
  return { x, normalized, traces, combined, projected, residual, ffnInput, gate, up, nonlinear, activated, ffn, next: add(residual, ffn) };
}

export const defaults = {
  preset: "full-rank",
  norm: "rms", position: "rope", base: 10000, causal: true, scale: true,
  attentionTemperature: 1, activation: "swiglu", generationTemperature: 1, topK: vocab.length,
};

export function forward(ids, settings = {}, outputWeights) {
  const options = { ...defaults, ...settings };
  const { embedding, output, parameters } = presetModels[options.preset];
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
  const logits = mul(final, outputWeights ?? output);
  return { embedded, positional, input, blocks, final, logits, probabilities: logits.map(softmax) };
}

const tokenLosses = (logits, targets) => logits.map((row, i) => logSumExp(row) - row[targets[i]]);

function outputGradient(states, probabilities, targets) {
  const errors = probabilities.map((row, i) => row.map((p, j) => p - Number(targets[i] === j)));
  const grad = matrix(model, vocab.length, (i, j) => mean(states.map((h, t) => h[i] * errors[t][j])));
  return { errors, grad };
}

const sgdStep = (weights, grad, rate) => matrix(model, vocab.length, (i, j) => weights[i][j] - rate * grad[i][j]);

export function trainingTrace(sequence, settings, rate = 0.12) {
  const { final, logits, probabilities } = forward(sequence.slice(0, -1), { ...settings, causal: true });
  const targets = sequence.slice(1);
  const losses = tokenLosses(logits, targets);
  const { errors, grad } = outputGradient(final, probabilities, targets);
  const { output } = presetModels[settings?.preset ?? defaults.preset];
  const updatedLogits = mul(final, sgdStep(output, grad, rate));
  const perturbedLoss = delta => mean(logits.map((row, i) => {
    const adjusted = row.map((z, j) => j === 0 ? z + delta * final[i][0] : z);
    return logSumExp(adjusted) - adjusted[targets[i]];
  }));
  const epsilon = 1e-4;
  return { targets, losses, loss: mean(losses), errors, grad, numeric: (perturbedLoss(epsilon) - perturbedLoss(-epsilon)) / (2 * epsilon),
    updatedLoss: mean(tokenLosses(updatedLogits, targets)) };
}

export const trainingConfig = Object.freeze({ seed: 42, epochs: 120, rate: 0.12 });
const trainingCache = new Map();

function hiddenStateRank(states) {
  const rows = states.map(row => row.slice());
  const tolerance = Math.max(...rows.flat().map(Math.abs)) * 1e-9;
  let rank = 0;
  for (let j = 0; j < model && rank < rows.length; j++) {
    let pivot = rank;
    for (let i = rank + 1; i < rows.length; i++) {
      if (Math.abs(rows[i][j]) > Math.abs(rows[pivot][j])) pivot = i;
    }
    if (Math.abs(rows[pivot][j]) <= tolerance) continue;
    [rows[rank], rows[pivot]] = [rows[pivot], rows[rank]];
    for (let i = rank + 1; i < rows.length; i++) {
      const scale = rows[i][j] / rows[rank][j];
      for (let k = j; k < model; k++) rows[i][k] -= scale * rows[rank][k];
    }
    rank++;
  }
  return rank;
}

function empiricalLossFloor(sequences) {
  const groups = new Map();
  for (const sequence of sequences) {
    for (let i = 1; i < sequence.length; i++) {
      const prefix = sequence.slice(0, i).join(",");
      const counts = groups.get(prefix) ?? Array(vocab.length).fill(0);
      counts[sequence[i]]++;
      groups.set(prefix, counts);
    }
  }
  const losses = [];
  for (const counts of groups.values()) {
    const total = counts.reduce((a, b) => a + b, 0);
    for (const count of counts) {
      for (let i = 0; i < count; i++) losses.push(-Math.log(count / total));
    }
  }
  return mean(losses);
}

export function trainOutputProjection(settings = {}, config = trainingConfig) {
  const options = { ...defaults, ...settings };
  const decoder = {
    preset: options.preset,
    norm: options.norm,
    position: options.position,
    base: options.position === "none" ? defaults.base : options.base,
    causal: true,
    scale: options.scale,
    attentionTemperature: options.attentionTemperature,
    activation: options.activation,
  };
  // Sampling controls do not change the frozen hidden states or the SGD trajectory.
  const key = JSON.stringify([decoder, initializationPresets[decoder.preset], examples, config]);
  const cached = trainingCache.get(key);
  if (cached) return cached;
  const { seed, epochs, rate } = config;
  const corpus = examples.map(sequence => ({
    states: forward(sequence.slice(0, -1), decoder).final,
    targets: sequence.slice(1),
  }));
  // With the decoder frozen, the hidden states can be reused across all SGD steps.
  let trained = presetModels[decoder.preset].output;
  const random = seededRandom(seed);
  const corpusLoss = () => mean(corpus.flatMap(({ states, targets }) => tokenLosses(mul(states, trained), targets)));
  const losses = [corpusLoss()];
  for (let epoch = 1; epoch <= epochs; epoch++) {
    const shuffled = corpus.slice();
    for (let i = shuffled.length - 1; i > 0; i--) {
      const j = Math.floor(random() * (i + 1));
      [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
    }
    for (const { states, targets } of shuffled) {
      const probabilities = mul(states, trained).map(softmax);
      const { grad } = outputGradient(states, probabilities, targets);
      trained = sgdStep(trained, grad, rate);
    }
    losses.push(corpusLoss());
  }
  const result = {
    decoder,
    weights: trained,
    losses,
    lossFloor: empiricalLossFloor(examples),
    hiddenRank: hiddenStateRank(corpus.flatMap(({ states }) => states)),
  };
  trainingCache.set(key, result);
  return result;
}

function samplingDistribution(logits, temperature, topK) {
  const top = logits.map((_, i) => i).sort((a, b) => logits[b] - logits[a]).slice(0, topK);
  return softmax(logits.map((value, id) => top.includes(id) ? value / temperature : -Infinity));
}

export function nextDistribution(ids, settings = {}, outputWeights) {
  const options = { ...defaults, ...settings, causal: true };
  const logits = forward(ids, options, outputWeights).logits.at(-1);
  return samplingDistribution(logits, options.generationTemperature, options.topK);
}
