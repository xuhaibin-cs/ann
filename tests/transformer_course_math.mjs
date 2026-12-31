import assert from "node:assert/strict";
import { test } from "node:test";
import {
  defaults, examples, forward, initializationPresets, nextDistribution,
  trainingConfig, trainingTrace, trainOutputProjection,
} from "../visualizer/static/math/transformer-math.js";

const sum = values => values.reduce((total, value) => total + value, 0);
const mean = values => sum(values) / values.length;
const near = (actual, expected, tolerance = 1e-10) =>
  assert.ok(Math.abs(actual - expected) < tolerance, `${actual} differs from ${expected}`);
const dot = (a, b) => sum(a.map((value, i) => value * b[i]));
const sm = logits => {
  const offset = Math.max(...logits);
  const exp = logits.map(score => Math.exp(score - offset));
  return exp.map(value => value / sum(exp));
};

function originalOutput() {
  return Array.from({length: 8}, (_, i) => Array.from({length: 8}, (_, j) =>
    0.65 * Math.sin((i + 1) * 2.17 + (j + 1) ** 2 * 1.21 + 21)));
}

function seededOutput() {
  let state = 101;
  const draw = () => {
    state = (1664525 * state + 1013904223) % (2 ** 32);
    return (2 * state / (2 ** 32) - 1) * 0.65 * Math.sqrt(3 / 2);
  };
  for (let i = 0; i < 64; i++) draw(); // The embedding is initialized first.
  return Array.from({length: 8}, () => Array.from({length: 8}, draw));
}

function fittedWithOracle(settings, initialWeights) {
  const corpus = examples.map(sequence => ({
    states: forward(sequence.slice(0, -1), {...settings, causal: true}).final,
    targets: sequence.slice(1),
  }));
  const weights = initialWeights.map(row => row.slice());
  const logits = h => weights[0].map((_, j) => dot(h, weights.map(row => row[j])));
  const loss = () => mean(corpus.flatMap(({states, targets}) =>
    states.map((h, i) => -Math.log(sm(logits(h))[targets[i]]))));
  const losses = [loss()];
  let state = 42;
  for (let epoch = 0; epoch < 120; epoch++) {
    const order = [0, 1, 2];
    for (let i = 2; i > 0; i--) {
      state = (1664525 * state + 1013904223) % (2 ** 32);
      const j = Math.floor((i + 1) * state / (2 ** 32));
      [order[i], order[j]] = [order[j], order[i]];
    }
    for (const index of order) {
      const {states, targets} = corpus[index];
      const probabilities = states.map(h => sm(logits(h)));
      for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) {
        weights[i][j] -= 0.12 * mean(states.map((h, t) =>
          h[i] * (probabilities[t][j] - Number(targets[t] === j))));
      }
    }
    losses.push(loss());
  }
  return {weights, losses};
}

test("seed and cache identity include the preset and decoder, excluding sampling controls", () => {
  assert.equal(defaults.preset, "full-rank");
  assert.equal(initializationPresets["full-rank"].seed, 101);
  assert.equal(trainingConfig.seed, 42);
  const full = trainOutputProjection();
  assert.strictEqual(full, trainOutputProjection({topK: 1, generationTemperature: 5, causal: false}));
  assert.notStrictEqual(full, trainOutputProjection({preset: "low-rank"}));
  assert.notStrictEqual(full, trainOutputProjection({activation: "relu"}));
  assert.notStrictEqual(full, trainOutputProjection({}, {...trainingConfig, seed: 43}));
  assert.strictEqual(
    trainOutputProjection({position: "none", base: 2}),
    trainOutputProjection({position: "none", base: 100000}),
  );
  near(full.lossFloor, Math.log(3) / 4);
  assert.equal(full.hiddenRank, 7);
  assert.equal(trainOutputProjection({preset: "low-rank"}).hiddenRank, 2);
  assert.equal(trainOutputProjection({preset: "low-rank", position: "absolute"}).hiddenRank, 6);
});

for (const [preset, makeWeights] of [["full-rank", seededOutput], ["low-rank", originalOutput]]) {
  test(`${preset}: independent output training, loss curve and sampling`, () => {
    for (const config of [{}, {activation: "relu"}, {position: "absolute", norm: "layer", base: 2, scale: false, attentionTemperature: 5}]) {
      const settings = {preset,...config};
      const initial = makeWeights();
      const expected = fittedWithOracle(settings, initial);
      const actual = trainOutputProjection(settings);
      actual.losses.forEach((loss, i) => near(loss, expected.losses[i]));
      actual.weights.flat().forEach((weight, i) => near(weight, expected.weights.flat()[i]));
      for (const sequence of examples) {
        const ids = sequence.slice(0, -1);
        for (const length of [1, 3, 4]) {
          const prefix = ids.slice(0, length);
          const h = forward(prefix, settings).final.at(-1);
          const logits = expected.weights[0].map((_, j) => dot(h, expected.weights.map(row => row[j])));
          for (const temperature of [.1, 1, 5]) for (const topK of [1, 2, 8]) {
            const order = logits.map((_, i) => i).sort((a, b) => logits[b] - logits[a]).slice(0, topK);
            const probabilities = sm(logits.map((z, j) => order.includes(j) ? z / temperature : -Infinity));
            nextDistribution(prefix, {...settings, topK, generationTemperature:temperature}, actual.weights)
              .forEach((p, j) => near(p, probabilities[j]));
          }
        }
      }
    }
  });

  test(`${preset}: causal prefix is invariant to every future token substitution`, () => {
    for (const sequence of examples) {
      const ids = sequence.slice(0, -1);
      const model = forward(ids, {preset});
      for (let i = 0; i < ids.length - 1; i++) {
        assert.deepEqual(forward(ids.slice(0, i + 1), {preset}).probabilities[i], model.probabilities[i]);
        for (let j = i + 1; j < ids.length; j++) for (let token = 0; token < 8; token++) {
          const altered = ids.slice();
          altered[j] = token;
          assert.deepEqual(forward(altered, {preset}).probabilities[i], model.probabilities[i]);
        }
        for (const block of model.blocks) for (const head of block.traces) {
          head.attention[i].slice(i + 1).forEach(value => assert.equal(value, 0));
          near(sum(head.attention[i]), 1);
        }
      }
    }
  });

  test(`${preset}: 192 finite-difference gradient entries`, () => {
    const settings = {preset, norm: "layer", position: "absolute", base: 2};
    const initial = makeWeights();
    for (const sequence of examples) {
      const {final, logits} = forward(sequence.slice(0,-1), settings);
      const trace = trainingTrace(sequence, settings);
      assert.deepEqual(trace.targets, sequence.slice(1));
      const lossAt = (a, b, change) => mean(logits.map((row, i) =>
        -Math.log(sm(row.map((v, j) => v + (j === b ? change * final[i][a] : 0)))[trace.targets[i]])));
      near(trace.loss, lossAt(0,0,0));
      for (let a = 0; a < 8; a++) for (let b = 0; b < 8; b++) {
        near(trace.grad[a][b], (lossAt(a,b,1e-5)-lossAt(a,b,-1e-5))/2e-5, 1e-9);
      }
      const step = initial.map((row, i) => row.map((value, j) => value - .12 * trace.grad[i][j]));
      near(trace.updatedLoss, mean(final.map((h, i) =>
        -Math.log(sm(step[0].map((_, j) => dot(h, step.map(row => row[j]))))[trace.targets[i]]))));
    }
  });
}

test("the low-rank teaching preset preserves the historical probabilities and RoPE cell", () => {
  const settings = {preset: "low-rank"};
  const ids = examples[0].slice(0, -1);
  const model = forward(ids, settings);
  near(model.probabilities[2][4], 0.11819471197098284);
  near(trainOutputProjection(settings).losses.at(-1), 0.7018380380112116);
  const attention = model.blocks[0].traces[0];
  near(dot(attention.projectedQuery[2], attention.projectedKey[0]) / 2, 3.2819085782094612);
  near(attention.masked[2][0], 1.7310052229526502);
});

test("each initial matrix in the fixed full-rank model attains its shape limit", async () => {
  // Read the initialized tensors without adding a mutable weight export to the browser API.
  const {readFile} = await import("node:fs/promises");
  const source = await readFile(new URL("../visualizer/static/math/transformer-math.js",import.meta.url),"utf8");
  const url = "data:text/javascript;base64," + Buffer.from(source + "\nexport {presetModels};").toString("base64");
  const {presetModels} = await import(url);
  function matrixRank(matrix) {
    const rows = matrix.map(row => row.slice());
    let pivotRow = 0;
    for (let j = 0; j < rows[0].length && pivotRow < rows.length; j++) {
      const i = rows.findIndex((row,n) => n >= pivotRow && Math.abs(row[j]) > 1e-9);
      if (i < 0) continue;
      [rows[pivotRow], rows[i]] = [rows[i], rows[pivotRow]];
      for (let n = pivotRow + 1; n < rows.length; n++) {
        const scale = rows[n][j] / rows[pivotRow][j];
        for (let k = j; k < rows[n].length; k++) rows[n][k] -= scale * rows[pivotRow][k];
      }
      pivotRow++;
    }
    return pivotRow;
  }
  for (const [preset, model] of Object.entries(presetModels)) {
    for (const matrix of [model.embedding,model.output,...model.parameters.flatMap(Object.values)]) {
      assert.equal(matrixRank(matrix), preset === "full-rank" ? Math.min(matrix.length,matrix[0].length) : 2);
    }
  }
});
