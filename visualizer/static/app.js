import { initLanguage, t } from "./core/language.js";
import { api } from "./core/api.js";
import { els, setBusy, setStatus } from "./core/dom.js";
import { displayToken } from "./core/format.js";
import { setTransformerState, state } from "./core/state.js";
import { renderANN, renderANNMathJourney, renderANNNeurons } from "./renderers/ann.js";
import { renderDiffusion } from "./renderers/diffusion.js";
import { modelForView, renderMetrics, renderView } from "./renderers/layout.js";
import { renderTraining } from "./renderers/training.js";
import { renderAttention, renderTransformer } from "./renderers/transformer.js";

const viewRenderers = {
  transformer: () => renderTransformer(els, state.snapshot, state.forward),
  training: () => renderTraining(els, state.snapshot),
  ann: () => renderANN(els, state.snapshot),
  diffusion: () => renderDiffusion(els, state.snapshot),
};

const viewStatus = () => ({
  ann: t("2 → 8 → 8 → 1 MLP on XOR, using Linear + Tanh + Sigmoid + MSE.", "用 2 → 8 → 8 → 1 的多层感知机学习异或，包含线性层、Tanh、Sigmoid 和均方误差。"),
  transformer: t("Enter a prompt to inspect or continue.", "输入提示词，查看内部状态或续写。"),
  diffusion: t("16 × 16 synthetic images with forward noise and an MLP that predicts the noise.", "用 16 × 16 合成图像演示前向加噪，并由多层感知机预测噪声。"),
  training: t("Track next-token loss and the latest sampled text.", "跟踪下一 token 的预测损失，并查看训练后的最新采样文本。"),
});

function initialView() {
  const requested = new URLSearchParams(window.location.search).get("view");
  return Object.hasOwn(viewRenderers, requested) ? requested : "ann";
}

function renderAll() {
  if (!state.snapshot || !state.forward) return;
  renderView(els, state);
  renderMetrics(els, state.snapshot, state.activeView);
  viewRenderers[state.activeView]?.();
}

function setView(view) {
  if (state.activeView === view) return;
  state.activeView = view;
  const url = new URL(window.location.href);
  url.searchParams.set("view", view);
  window.history.replaceState(null, "", url);
  renderView(els, state);
  setStatus(viewStatus()[view] || t("Ready.", "就绪。"));
  requestAnimationFrame(renderAll);
}

async function withBusy(task) {
  setBusy(true);
  try {
    await task();
  } catch (err) {
    setStatus(err.message, true);
  } finally {
    setBusy(false);
  }
}

async function inspect() {
  await withBusy(async () => {
    const data = await api("/api/forward", { prompt: els.prompt.value });
    setTransformerState(data);
    setStatus(t(`Inspected ${data.tokens.length} tokens. Most likely next token: ${displayToken(data.nextToken)}.`, `已检查 ${data.tokens.length} 个 token。最可能的下一 token 为 ${displayToken(data.nextToken)}。`));
    renderAll();
  });
}

async function generate() {
  await withBusy(async () => {
    const data = await api("/api/generate", {
      prompt: els.prompt.value,
      maxNewTokens: Number(els.maxTokens.value),
      temperature: Number(els.temperature.value),
    });
    setTransformerState(data.forward);
    renderOutputText();
    setStatus(t(`Generated ${data.generated.length} tokens.`, `已生成 ${data.generated.length} 个 token。`));
    renderAll();
  });
}

async function trainTransformer() {
  await withBusy(async () => {
    const data = await api("/api/train", { steps: Number(els.trainSteps.value) });
    setTransformerState(data.forward, data.snapshot);
    renderOutputText();
    setStatus(t(`Trained ${data.trainedSteps} step(s). Latest loss ${data.losses.at(-1).toFixed(4)}.`, `已训练 ${data.trainedSteps} 步，最新损失为 ${data.losses.at(-1).toFixed(4)}。`));
    renderAll();
  });
}

async function trainANN() {
  await withBusy(async () => {
    const data = await api("/api/ann/train", { steps: Number(els.annSteps.value) });
    state.snapshot.ann = data.ann;
    setStatus(t(`Trained Classic ANN ${data.trainedSteps} step(s). Latest XOR loss ${data.losses.at(-1).toFixed(4)}.`, `经典神经网络已训练 ${data.trainedSteps} 步，最新异或损失为 ${data.losses.at(-1).toFixed(4)}。`));
    renderAll();
  });
}

async function trainDiffusion() {
  await withBusy(async () => {
    const data = await api("/api/diffusion/train", { steps: Number(els.diffusionSteps.value) });
    state.snapshot.diffusion = data.diffusion;
    setStatus(t(`Trained diffusion ${data.trainedSteps} step(s). Latest denoising loss ${data.losses.at(-1).toFixed(4)}.`, `扩散模型已训练 ${data.trainedSteps} 步，最新去噪损失为 ${data.losses.at(-1).toFixed(4)}。`));
    renderAll();
  });
}

async function sampleDiffusion() {
  await withBusy(async () => {
    const data = await api("/api/diffusion/sample", {});
    state.snapshot.diffusion = data.diffusion;
    setStatus(t("Sampled a reverse diffusion trajectory from Gaussian noise.", "已从高斯噪声采样一条反向扩散轨迹。"));
    renderAll();
  });
}

function renderOutputText() {
  const sample = state.snapshot?.latestSample;
  els.generatedText.textContent = sample || t("Train or generate to inspect model behavior here.", "训练模型或生成文本，在这里查看结果。");
  els.trainingText.textContent = sample || t("Train the Transformer to collect a loss curve and sample text.", "训练 Transformer 后，这里会显示损失曲线和采样文本。");
}

async function boot() {
  try {
    const data = await api("/api/state");
    setTransformerState(data.forward, data.snapshot);
    renderOutputText();
    setStatus(viewStatus()[state.activeView]);
    renderAll();
  } catch (err) {
    setStatus(err.message, true);
  }
}

state.activeView = initialView();
renderView(els, state);

els.modelButtons.forEach(button => {
  button.addEventListener("click", () => {
    if (modelForView(state.activeView) !== button.dataset.model) setView(button.dataset.model);
  });
});
els.viewButtons.forEach((button) => {
  button.addEventListener("click", () => setView(button.dataset.view));
});
els.inspectBtn.addEventListener("click", inspect);
els.generateBtn.addEventListener("click", generate);
els.trainBtn.addEventListener("click", trainTransformer);
els.annTrainBtn.addEventListener("click", trainANN);
els.diffusionTrainBtn.addEventListener("click", trainDiffusion);
els.diffusionSampleBtn.addEventListener("click", sampleDiffusion);
els.annLayerSelect.addEventListener("change", () => renderANNNeurons(els, state.snapshot?.ann));
els.annSampleSelect.addEventListener("change", () => renderANNMathJourney(els, state.snapshot?.ann));
els.layerSelect.addEventListener("change", () => renderAttention(els, state.forward));
els.headSelect.addEventListener("change", () => renderAttention(els, state.forward));
window.addEventListener("resize", renderAll);

initLanguage(() => {
  if (!state.snapshot) return;
  setStatus(viewStatus()[state.activeView]);
  renderOutputText();
  renderAll();
});
boot();
