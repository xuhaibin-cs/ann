import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {mkdir, readFile, writeFile} from "node:fs/promises";
import {join, resolve} from "node:path";

const project = resolve(process.argv[2] ?? ".");
const destination = resolve(process.argv[3] ?? ".");
const source = await readFile(join(project,"visualizer/static/math/transformer-math.js"),"utf8");
const initSeeds = [101,102,103,104,105,106,107,108,109,110];
const shuffleSeeds = [7,42,73];
const epochs = [120,1200];
const positions = ["rope","absolute"];
const methods = ["shared-rank2","independent-rank2","full-rank"];
const commonOutputSeed = 9001;
const rows = [];

function symmetricUnitVariance(random) {
  return (2 * random() - 1) * Math.sqrt(3);
}

// Both factorized arms consume the same row-factor stream and matrix-local column-factor
// stream. The shared arm substitutes the first column factor of each output width.
function factorizedInitializer(seededRandom, seed, shared) {
  const rowDraw = seededRandom(seed);
  const colDraw = seededRandom(seed + 10000);
  const sharedByWidth = new Map();
  return (height,width) => {
    const a = Array.from({length:height}, () => [symmetricUnitVariance(rowDraw),symmetricUnitVariance(rowDraw)]);
    let b = Array.from({length:width}, () => [symmetricUnitVariance(colDraw),symmetricUnitVariance(colDraw)]);
    if (shared) {
      if (!sharedByWidth.has(width)) sharedByWidth.set(width,b);
      b = sharedByWidth.get(width);
    }
    return a.map(([u,v]) => b.map(([x,y]) => (0.65/2) * (u*x+v*y)));
  };
}

function matrixRank(matrix) {
  const a = matrix.map(row => row.slice());
  const tolerance = Math.max(...a.flat().map(Math.abs)) * 1e-9;
  let rank = 0;
  for(let j=0;j<a[0].length && rank<a.length;j++) {
    let pivot=rank;
    for(let i=rank+1;i<a.length;i++) if(Math.abs(a[i][j])>Math.abs(a[pivot][j]))pivot=i;
    if(Math.abs(a[pivot][j])<=tolerance)continue;
    [a[rank],a[pivot]]=[a[pivot],a[rank]];
    for(let i=rank+1;i<a.length;i++){
      const scale=a[i][j]/a[rank][j];
      for(let k=j;k<a[i].length;k++)a[i][k]-=scale*a[rank][k];
    }
    rank++;
  }
  return rank;
}

for (const initializationSeed of initSeeds) for (const method of methods) {
  // A fresh module instance isolates both the model substitution and the training cache.
  const trial = source + `\nexport {buildWeights,presetModels,uniformInitializer,seededRandom};\n// ${method} ${initializationSeed}\n`;
  const course = await import("data:text/javascript;base64," + Buffer.from(trial).toString("base64"));
  const init = method === "full-rank" ? course.uniformInitializer(initializationSeed)
    : factorizedInitializer(course.seededRandom,initializationSeed,method === "shared-rank2");
  const model = course.buildWeights(init);
  model.output = course.buildWeights(course.uniformInitializer(commonOutputSeed)).output;
  const decoderRanks = [model.embedding,...model.parameters.flatMap(Object.values)].map(matrixRank);
  assert.ok(decoderRanks.every(rank=>rank===(method === "full-rank" ? 8 : 2)));
  assert.equal(matrixRank(model.output),8);
  course.presetModels["full-rank"] = model;
  const [example] = course.examples;
  for (const position of positions) for (const seed of shuffleSeeds) {
    const settings = {position};
    const longRun = course.trainOutputProjection(settings,{seed, epochs:epochs.at(-1), rate:0.12});
    for (const n of epochs) {
      const fit = n === epochs.at(-1) ? longRun : course.trainOutputProjection(settings,{seed, epochs:n, rate:0.12});
      assert.equal(fit.losses.at(-1),longRun.losses[n]);
      const study = course.nextDistribution(example.slice(0,3),settings,fit.weights);
      const ending = course.nextDistribution(example.slice(0,4),settings,fit.weights);
      const top = study.map((_,i)=>i).sort((a,b)=>study[b]-study[a]).slice(0,2);
      const targets = course.examples.flatMap(sequence =>
        course.forward(sequence.slice(0,-1),settings,fit.weights).probabilities.map((p,i)=>p[sequence[i+1]]));
      rows.push({method,initialization_seed:initializationSeed,shuffle_seed:seed,common_WU_seed:commonOutputSeed,
        position,epochs:n,updates:3*n,initial_loss:fit.losses[0],final_loss:fit.losses.at(-1),
        hidden_rank:fit.hiddenRank,p_math:study[4],p_models:study[6],p_end_after_math:ending[7],
        mean_target_probability:targets.reduce((sum,p)=>sum+p,0)/targets.length,
        top_one:course.vocab[top[0]],top_two:course.vocab[top[1]],both_true_targets_in_top_two:Number(top.includes(4)&&top.includes(6))});
    }
  }
}

const columns = Object.keys(rows[0]);
const csv = [columns.join(","),...rows.map(row=>columns.map(key=>JSON.stringify(row[key])).join(","))].join("\n")+"\n";
const fmt = (numbers, percent=false) => {
  const a=numbers.slice().sort((x,y)=>x-y), mid=(a[(a.length-1)>>1]+a[a.length>>1])/2;
  const value=n=>percent?`${(n*100).toFixed(1)}%`:n.toFixed(3);
  return `${value(mid)} [${value(a[0])}, ${value(a.at(-1))}]`;
};
const lines = [
  "# MiniANN controlled initialization study", "",
  "All arms share an identical full-rank WU initialization from seed 9001. SGD updates only WU. The original sinusoidal preset is available in the course, while the shared rank-2 arm here is an independently generated control.", "",
  "## Design", "",
  "- Cross initialization seeds 101–110 with shuffle seeds 7, 42, and 73. Use both RoPE and additive sinusoids, with 120 and 1,200 epochs (360 and 3,600 SGD updates). This produces 360 recorded endpoints.",
  "- The two rank-2 arms use the same row-factor streams. The independent arm draws new column factors for each matrix. The shared arm reuses the first column factors of each output width. Both match the nominal second moment of uniform initialization. We verify each matrix's numerical rank.",
  "- Record mean corpus cross-entropy, the numerical rank of H across the distinct causal prefixes, the probabilities of math, models, and the end token after math, mean true-target probability, and the number of runs where math and models both rank in the top two.",
  "- Report causal probabilities at sampling temperature 1 over the full vocabulary. Each summary cell reports the median [minimum, maximum] across ten initialization seeds and three shuffle seeds. Evaluation uses the same toy sequences as training.", "",
  "## Result", "",
  "| Arm | Position | Epochs | Initial loss | Final loss | H rank | p(math) | p(models) | p(end after math) | Mean p(target) | Both targets in top two |",
  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
];
for(const method of methods)for(const position of positions)for(const n of epochs){
  const group = rows.filter(r=>r.method===method&&r.position===position&&r.epochs===n);
  assert.equal(group.length,30);
  const methodLabel = {"shared-rank2":"Shared rank 2","independent-rank2":"Independent rank 2","full-rank":"Full rank"}[method];
  const rank = [...new Set(group.map(r=>r.hidden_rank))].sort((a,b)=>a-b).join(", ");
  const stat = (key, percent) => fmt(group.map(r=>r[key]),percent);
  lines.push(`| ${methodLabel} | ${position === "rope" ? "RoPE" : "Additive sinusoids"} | ${n} | ${stat("initial_loss")} | ${stat("final_loss")} | ${rank} | ${stat("p_math",true)} | ${stat("p_models",true)} | ${stat("p_end_after_math",true)} | ${stat("mean_target_probability",true)} | ${group.reduce((n,r)=>n+r.both_true_targets_in_top_two,0)}/30 |`);
}
lines.push("", "## Interpretation and limits", "",
  "With RoPE, the shared rank-2 arm had hidden-state rank 2 across the tested configurations. Both the independent rank-2 and full-rank arms had rank 7 across the seven distinct prefixes. The shared row space, as well as individual matrix ranks, matters in this example.", "",
  "The three runs per initialization are repeated measurements over closely spaced seeds from a linear congruential generator. They are not 30 independent initializations. For example, at 120 epochs with additive sinusoids, the independent-rank-2 arm reached both targets in the top two in 24/30 runs and the full-rank arm in 18/30. In this case all three shuffles agree within each initialization, so the counts correspond to 8/10 and 6/10 initializations. These results describe this seed panel and corpus. They do not establish general superiority of one initialization family.", "",
  "## Reproduce", "",
  "From the repository root with Node.js 22:", "",
  "\`\`\`sh",
  "study_output=$(mktemp -d)",
  "node scripts/transformer_initialization_study.mjs . \"$study_output\"",
  "\`\`\`", "",
  "The script writes the report and per-run CSV to the selected directory. It reads the course module and runs isolated in-memory variants. Earlier standalone experiments used a previous course module and are historical baselines. Use this script for the current reproducible study.", "",
  `Course math module SHA-256: \`${createHash("sha256").update(source).digest("hex")}\`.`, "");
await mkdir(destination,{recursive:true});
await writeFile(join(destination,"controlled_initialization_runs.csv"),csv);
await writeFile(join(destination,"controlled_initialization_report.md"),lines.join("\n"));
console.log(lines.join("\n"));
