import { t } from "../core/language.js";
import { renderLineChart } from "./canvas.js";

export function renderTraining(els, snapshot) {
  renderLineChart(els.lossChart, snapshot.lossHistory || [], {
    width: 720,
    height: 220,
    pad: 28,
    stroke: "#2563eb",
    emptyMessage: t("Train a few steps to draw the loss curve.", "训练几步后即可查看损失曲线。"),
  });
}
