import { t } from "../core/language.js";
import { escapeHtml, fmtShape, formatMaybe } from "../core/format.js";

export function renderANN(els, snapshot) {
  const ann = snapshot.ann;
  if (!ann) return;
  els.annSummary.textContent = t(`step ${ann.step} | loss ${ann.loss.toFixed(4)} | params ${ann.parameterCount}`, `步数 ${ann.step} | 损失 ${ann.loss.toFixed(4)} | 参数量 ${ann.parameterCount}`);
  els.annLegend.innerHTML = `
    <span><i class="legend-swatch class-zero"${t("></i>class 0", "></i>类别 0")}</span>
    <span><i class="legend-swatch boundary"></i>p=0.5</span>
    <span><i class="legend-swatch class-one"${t("></i>class 1", "></i>类别 1")}</span>
  `;
  renderANNBoundary(els.annCanvas, ann);
  renderANNSampleSelect(els, ann);
  renderANNMathJourney(els, ann);
  els.annActivations.innerHTML = ann.activations
    .map(
      (item) => `<div class="ann-row">
        <strong>${item.name} ${fmtShape(item.shape)}</strong>
        ${t("<span>mean ", "<span>均值 ")}${item.mean.toFixed(3)}${t(" | std ", " | 标准差 ")}${item.std.toFixed(3)}${t(" | range ", " | 范围 ")}${item.min.toFixed(3)}..${item.max.toFixed(3)}</span>
      </div>`,
    )
    .join("");
  els.annPredictions.innerHTML = ann.points
    .map((point, i) => {
      const pred = ann.predictions[i];
      return `<div class="ann-row">
        <strong>(${point.x}, ${point.y}) -> ${point.label}</strong>
        ${t("<span>prediction ", "<span>预测 ")}${pred.toFixed(4)}${t(" | class ", " | 类别 ")}${pred >= 0.5 ? 1 : 0}</span>
      </div>`;
    })
    .join("");
  renderANNLayerSelect(els, ann);
  renderANNNeurons(els, ann);
}

export function renderANNMathJourney(els, ann) {
  if (!ann?.mathTrace) return;
  const trace = ann.mathTrace;
  const sampleIndex = Number(els.annSampleSelect.value || 1);
  const sample = trace.samples[sampleIndex] || trace.samples[0];
  const firstLayer = sample.layers[0];
  const secondLayer = sample.layers[1];
  const outputLayer = sample.layers.at(-1);
  const neuronIndex = 0;
  const firstTerms = firstLayer.contributions
    .map((row, inputIndex) => `${formatNumber(firstLayer.input[inputIndex])} × ${formatNumber(firstLayer.weights[inputIndex][neuronIndex])}`)
    .join(" + ");
  const hiddenVector = vectorPreview(firstLayer.activation);
  const secondVector = vectorPreview(secondLayer.activation);
  const outputTerms = outputLayer.contributions
    .slice(0, 4)
    .map((row, inputIndex) => `${formatNumber(outputLayer.input[inputIndex])}×${formatNumber(outputLayer.weights[inputIndex][0])}`)
    .join(" + ");
  const update = trace.lastUpdate;

  const cards = [
    mathCard(
      1,
      t("Input", "输入"),
      t("A sample enters as a feature vector with its target label.", "样本由输入特征向量和目标标签组成。"),
      "x = [x₁, x₂],  y ∈ {0, 1}",
      t(`x = ${vector(sample.input)}, y = ${formatNumber(sample.target)} · shape [1 × 2]`, `x = ${vector(sample.input)}, y = ${formatNumber(sample.target)} · 形状 [1 × 2]`),
    ),
    mathCard(
      2,
      t("Weighted sum", "加权求和"),
      t("Each neuron multiplies every input by a weight, adds the contributions, then adds its bias.", "每个神经元将各项输入乘以对应的权重，求和后再加上偏置。"),
      "zⱼ = Σᵢ xᵢwᵢⱼ + bⱼ",
      t(`L0 neuron 0: ${firstTerms} + ${formatNumber(firstLayer.bias[0])} = ${formatNumber(firstLayer.z[0])}`, `第 0 层神经元 0：${firstTerms} + ${formatNumber(firstLayer.bias[0])} = ${formatNumber(firstLayer.z[0])}`),
    ),
    mathCard(
      3,
      t("Activation", "激活"),
      t("Tanh bends the linear result, allowing the network to represent a nonlinear XOR boundary.", "Tanh 对线性结果做非线性变换，使网络能表示异或的非线性边界。"),
      "aⱼ = tanh(zⱼ)",
      `a₀ = tanh(${formatNumber(firstLayer.z[0])}) = ${formatNumber(firstLayer.activation[0])}`,
    ),
    mathCard(
      4,
      t("Hidden features", "隐藏特征"),
      t("The first hidden vector becomes the next layer's input. A second Linear + Tanh transformation recombines it.", "第一层隐藏向量进入下一层，由第二组线性变换和 Tanh 重新组合。"),
      "h² = tanh(h¹W² + b²)",
      t(`h¹ = ${hiddenVector} → h² = ${secondVector} · each has shape [1 × 8]`, `h¹ = ${hiddenVector} → h² = ${secondVector} · 形状均为 [1 × 8]`),
    ),
    mathCard(
      5,
      t("Output prediction", "输出预测"),
      t("The output neuron forms one final weighted sum; Sigmoid converts it to a probability.", "输出神经元做最后一次加权求和，由 Sigmoid 将其转换为概率。"),
      "ŷ = σ(z³) = 1 / (1 + e⁻ᶻ³)",
      `z³ = ${outputTerms} + … + b = ${formatNumber(outputLayer.z[0])}; ŷ = ${formatNumber(sample.prediction)}`,
    ),
    mathCard(
      6,
      t("Calculate error", "计算误差"),
      t("Mean squared error measures prediction distance. Training minimizes the mean over all four XOR samples.", "均方误差度量预测与标签的差距，训练目标是减小四个异或样本的平均误差。"),
      "L = (1/N) Σᵢ(ŷᵢ − yᵢ)²",
      t(`sample error = (${formatNumber(sample.prediction)} − ${formatNumber(sample.target)})² = ${formatNumber(sample.sampleSquaredError)}; batch L = ${formatNumber(trace.loss)}`, `样本误差 = (${formatNumber(sample.prediction)} − ${formatNumber(sample.target)})² = ${formatNumber(sample.sampleSquaredError)}；批次损失 L = ${formatNumber(trace.loss)}`),
    ),
    mathCard(
      7,
      t("Chain rule", "链式法则"),
      t("The loss gradient is multiplied by the local Sigmoid derivative to obtain responsibility at the output logit.", "将损失梯度乘以 Sigmoid 的局部导数，得到损失对输出 logit 的梯度。"),
      "∂L/∂z³ = (∂L/∂ŷ)(∂ŷ/∂z³)",
      `${formatNumber(sample.dLossDPrediction)} × ${formatNumber(sample.outputActivationDerivative)} = ${formatNumber(sample.dLossDOutputZ)}`,
    ),
    mathCard(
      8,
      t("Backpropagate", "反向传播"),
      t("Responsibility moves right-to-left. Every layer computes parameter gradients and passes an input gradient backward.", "梯度从后向前传递。每一层计算自身的参数梯度，并把输入梯度传给前一层。"),
      "∂L/∂Wˡ = (aˡ⁻¹)ᵀδˡ,  δˡ⁻¹ = (δˡWˡᵀ) ⊙ f′(zˡ⁻¹)",
      t(`gradient norms: output ${formatNumber(norm(outputLayer.weightGrad))} → hidden 2 ${formatNumber(norm(secondLayer.weightGrad))} → hidden 1 ${formatNumber(norm(firstLayer.weightGrad))}`, `梯度范数：输出层 ${formatNumber(norm(outputLayer.weightGrad))} → 隐藏层 2 ${formatNumber(norm(secondLayer.weightGrad))} → 隐藏层 1 ${formatNumber(norm(firstLayer.weightGrad))}`),
    ),
    mathCard(
      9,
      t("Update parameters", "更新参数"),
      t("This lab uses Adam: an adaptive form of gradient descent that tracks gradient moments.", "实验使用 Adam，根据梯度的一阶和二阶矩估计自适应地更新参数。"),
      "m̂ₜ=mₜ/(1−β₁ᵗ), v̂ₜ=vₜ/(1−β₂ᵗ), θₜ=θₜ₋₁−ηm̂ₜ/(√v̂ₜ+ε)",
      update
        ? `${escapeHtml(update.parameter)}[0,0]: ${formatPrecise(update.oldValue)} ${signed(update.delta)} = ${formatPrecise(update.newValue)}`
        : t(`No update yet. Click Train ANN; η = ${trace.optimizer.learningRate}, β₁ = ${trace.optimizer.beta1}, β₂ = ${trace.optimizer.beta2}.`, `参数尚未更新。点击「训练神经网络」。η = ${trace.optimizer.learningRate}，β₁ = ${trace.optimizer.beta1}，β₂ = ${trace.optimizer.beta2}。`),
    ),
    mathCard(
      10,
      t("Repeat", "重复"),
      t("The next iteration runs the same equations with updated parameters. Useful features emerge because updates reduce total loss.", "下一轮使用更新后的参数重复相同公式。参数更新帮助网络学到能降低损失的特征。"),
      t("forward → loss → backward → update → repeat", "前向 → 损失 → 反向 → 更新 → 重复"),
      t(`current step ${ann.step}; current loss ${formatNumber(trace.loss)}${ann.lossHistory.length ? `; recorded iterations ${ann.lossHistory.length}` : ""}`, `当前步数 ${ann.step}；当前损失 ${formatNumber(trace.loss)}${ann.lossHistory.length ? `；已记录迭代 ${ann.lossHistory.length} 次` : ""}`),
    ),
  ];
  els.annMathJourney.innerHTML = cards.join("");
}

export function renderANNNeurons(els, ann) {
  if (!ann) return;
  const layerIndex = Number(els.annLayerSelect.value || 0);
  const layer = ann.neurons[layerIndex];
  if (!layer) {
    els.annNeurons.innerHTML = "";
    return;
  }
  els.annNeurons.innerHTML = layer.neurons
    .map((neuron) => {
      const maxAbs = Math.max(...neuron.contributions.map((v) => Math.abs(v)), 1e-9);
      const rows = neuron.contributions
        .map((value, i) => {
          const width = (Math.abs(value) / maxAbs) * 50;
          const klass = value < 0 ? "contrib-row negative" : "contrib-row";
          return `<div class="${klass}">
            <span>x${i}</span>
            <span class="contrib-bar"><span style="width:${width}%"></span></span>
            <span>${value.toFixed(3)}</span>
          </div>`;
        })
        .join("");
      const grad = neuron.gradZ === null ? t("pending", "待计算") : neuron.gradZ.toExponential(2);
      const gradBias = neuron.gradBias === null ? t("pending", "待计算") : neuron.gradBias.toExponential(2);
      return `<div class="neuron-card">
        ${t("<strong>Neuron ", "<strong>神经元 ")}${neuron.index}</strong>
        <div class="neuron-meta">
          z ${neuron.z.toFixed(4)} | a ${neuron.activation.toFixed(4)} | b ${formatMaybe(neuron.bias)}
          ${t("<br />grad z ", "<br />z 梯度 ")}${grad}${t(" | grad b ", " | b 梯度 ")}${gradBias}
        </div>
        ${rows}
      </div>`;
    })
    .join("");
}

function renderANNSampleSelect(els, ann) {
  const oldSample = els.annSampleSelect.value || "1";
  els.annSampleSelect.innerHTML = ann.mathTrace.samples
    .map((sample) => `<option value="${sample.index}">x = (${sample.input.join(", ")}), y = ${sample.target}</option>`)
    .join("");
  els.annSampleSelect.value = String(Math.min(Number(oldSample), ann.mathTrace.samples.length - 1));
}

function mathCard(number, title, explanation, formula, calculation) {
  return `<article class="math-step">
    <div class="math-step-number">${number}</div>
    <div class="math-step-copy">
      <h3>${title}</h3>
      <p>${explanation}</p>
      <div class="math-formula">${formula}</div>
      <div class="math-calculation">${calculation}</div>
    </div>
  </article>`;
}

function vector(values) {
  return `[${values.map(formatNumber).join(", ")}]`;
}

function vectorPreview(values) {
  const preview = values.slice(0, 4).map(formatNumber).join(", ");
  return `[${preview}${values.length > 4 ? ", …" : ""}]`;
}

function formatNumber(value) {
  const number = Number(value);
  if (Math.abs(number) > 0 && Math.abs(number) < 0.001) return number.toExponential(2);
  return number.toFixed(4);
}

function formatPrecise(value) {
  return Number(value).toFixed(7);
}

function norm(values) {
  return Math.sqrt(values.flat(Infinity).reduce((sum, value) => sum + value * value, 0));
}

function signed(value) {
  return value < 0 ? `− ${formatNumber(Math.abs(value))}` : `+ ${formatNumber(value)}`;
}

function renderANNLayerSelect(els, ann) {
  const oldLayer = els.annLayerSelect.value || "0";
  els.annLayerSelect.innerHTML = ann.neurons
    .map((layer) => `<option value="${layer.index}">L${layer.index}</option>`)
    .join("");
  const maxLayer = Math.max(ann.neurons.length - 1, 0);
  els.annLayerSelect.value = String(Math.min(Number(oldLayer), maxLayer));
}

function renderANNBoundary(canvas, ann) {
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const cssWidth = canvas.clientWidth || canvas.width;
  const cssHeight = canvas.clientHeight || canvas.height;
  canvas.width = Math.floor(cssWidth * dpr);
  canvas.height = Math.floor(cssHeight * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssWidth, cssHeight);

  const grid = ann.decision;
  const pad = 34;
  const availableW = cssWidth - pad * 2;
  const availableH = cssHeight - pad * 2;
  const plotSize = Math.max(Math.min(availableW, availableH), 1);
  const left = pad + Math.max((availableW - plotSize) / 2, 0);
  const top = pad + Math.max((availableH - plotSize) / 2, 0);
  const plotW = plotSize;
  const plotH = plotSize;
  const cellW = plotW / grid.size;
  const cellH = plotH / grid.size;
  for (let y = 0; y < grid.size; y += 1) {
    for (let x = 0; x < grid.size; x += 1) {
      const p = grid.values[y][x];
      const red = Math.round(245 - p * 80);
      const green = Math.round(238 - p * 58);
      const blue = Math.round(220 + p * 22);
      ctx.fillStyle = `rgb(${red}, ${green}, ${blue})`;
      ctx.fillRect(left + x * cellW, top + y * cellH, Math.ceil(cellW), Math.ceil(cellH));
    }
  }

  ctx.strokeStyle = "#1f2933";
  ctx.lineWidth = 1;
  ctx.strokeRect(left, top, plotW, plotH);
  ctx.fillStyle = "#65717e";
  ctx.font = "12px system-ui";
  ctx.fillText("x1", left + plotW + 8, top + plotH + 4);
  ctx.fillText("x2", left - 24, top - 10);
  ctx.fillText("p(y=1)", left, top - 10);

  ann.points.forEach((point) => {
    const x = left + ((point.x - grid.xMin) / (grid.xMax - grid.xMin)) * plotW;
    const y = top + ((point.y - grid.yMin) / (grid.yMax - grid.yMin)) * plotH;
    ctx.beginPath();
    ctx.arc(x, y, 8, 0, Math.PI * 2);
    ctx.fillStyle = point.label ? "#0f766e" : "#b45309";
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.fillStyle = "#1f2933";
    ctx.font = "12px ui-monospace, monospace";
    ctx.fillText(String(point.label), x + 11, y + 4);
  });
}
