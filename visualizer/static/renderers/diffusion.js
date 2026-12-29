import { t } from "../core/language.js";
import { drawPixelImage, renderLineChart } from "./canvas.js";

export function renderDiffusion(els, snapshot) {
  const diffusion = snapshot.diffusion;
  if (!diffusion) return;
  els.diffusionSummary.textContent = t(`step ${diffusion.step} | params ${diffusion.parameterCount} | T ${diffusion.config.timesteps}`, `训练步数 ${diffusion.step} | 参数量 ${diffusion.parameterCount} | T ${diffusion.config.timesteps}`);
  const forwardItems = [
    { t: t("clean", "原图"), image: diffusion.forward.clean },
    ...diffusion.forward.noisy.map((item) => ({ t: `t=${item.t}`, image: item.image })),
  ];
  renderImageStrip(els.forwardDiffusion, forwardItems);
  renderImageStrip(
    els.reverseDiffusion,
    diffusion.sample.frames.map((item) => ({ t: `t=${item.t}`, image: item.image })),
  );
  renderLineChart(els.diffusionLossChart, diffusion.lossHistory || [], {
    width: 720,
    height: 180,
    pad: 26,
    stroke: "#b45309",
    emptyMessage: t("Train the diffusion denoiser to draw its noise-prediction loss.", "训练去噪器后即可查看噪声预测损失。"),
  });
}

function renderImageStrip(container, items) {
  container.innerHTML = items
    .map((item, index) => `<div class="image-tile"><canvas data-image-index="${index}" width="16" height="16"></canvas><span>${item.t}</span></div>`)
    .join("");
  container.querySelectorAll("canvas").forEach((canvas, index) => {
    drawPixelImage(canvas, items[index].image);
  });
}
