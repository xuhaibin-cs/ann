import { t } from "../core/language.js";

export const modelForView = (view) => view === "training" ? "transformer" : view;

function setSelected(button, selected) {
  button.classList.toggle("active", selected);
  button.setAttribute("aria-pressed", String(selected));
}

export function renderView(els, state) {
  const { activeView } = state;
  const activeModel = modelForView(activeView);
  els.modelButtons.forEach(button => setSelected(button, button.dataset.model === activeModel));
  els.transformerViews.hidden = activeModel !== "transformer";
  els.viewButtons.forEach(button => setSelected(button, button.dataset.view === activeView));
  els.views.forEach(view => view.classList.toggle("active", view.dataset.viewPanel === activeView));
}

export function renderMetrics(els, snapshot, activeView) {
  els.metrics.innerHTML = metricItems(snapshot, activeView)
    .map(([label, value]) => `<div class="metric"><span>${label}</span><strong>${value}</strong></div>`)
    .join("");
}

function metricItems(snapshot, activeView) {
  if (activeView === "ann" && snapshot.ann) {
    return [
      [t("ANN step", "神经网络步数"), snapshot.ann.step],
      [t("XOR loss", "异或损失"), snapshot.ann.loss.toFixed(4)],
      [t("Params", "参数量"), snapshot.ann.parameterCount.toLocaleString()],
      [t("Param norm", "参数范数"), snapshot.ann.paramNorm.toFixed(2)],
    ];
  }
  if (activeView === "diffusion" && snapshot.diffusion) {
    const losses = snapshot.diffusion.lossHistory || [];
    return [
      [t("Diff step", "扩散训练步数"), snapshot.diffusion.step],
      [t("Timesteps", "扩散时间步"), snapshot.diffusion.config.timesteps],
      [t("Params", "参数量"), snapshot.diffusion.parameterCount.toLocaleString()],
      [t("Loss", "损失"), losses.length ? losses.at(-1).toFixed(4) : t("pending", "待训练")],
    ];
  }
  return [
    [t("GPT step", "GPT 训练步数"), snapshot.step],
    [t("Params", "参数量"), snapshot.parameterCount.toLocaleString()],
    [t("Param norm", "参数范数"), snapshot.paramNorm.toFixed(2)],
    [t("Grad norm", "梯度范数"), snapshot.gradNorm.toFixed(2)],
  ];
}
