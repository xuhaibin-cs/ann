# MiniANN controlled initialization study

All arms share an identical full-rank WU initialization from seed 9001. SGD updates only WU. The original sinusoidal preset is available in the course, while the shared rank-2 arm here is an independently generated control.

## Design

- Cross initialization seeds 101–110 with shuffle seeds 7, 42, and 73. Use both RoPE and additive sinusoids, with 120 and 1,200 epochs (360 and 3,600 SGD updates). This produces 360 recorded endpoints.
- The two rank-2 arms use the same row-factor streams. The independent arm draws new column factors for each matrix. The shared arm reuses the first column factors of each output width. Both match the nominal second moment of uniform initialization. We verify each matrix's numerical rank.
- Record mean corpus cross-entropy, the numerical rank of H across the distinct causal prefixes, the probabilities of math, models, and the end token after math, mean true-target probability, and the number of runs where math and models both rank in the top two.
- Report causal probabilities at sampling temperature 1 over the full vocabulary. Each summary cell reports the median [minimum, maximum] across ten initialization seeds and three shuffle seeds. Evaluation uses the same toy sequences as training.

## Result

| Arm | Position | Epochs | Initial loss | Final loss | H rank | p(math) | p(models) | p(end after math) | Mean p(target) | Both targets in top two |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Shared rank 2 | RoPE | 120 | 2.600 [1.974, 3.120] | 1.425 [0.661, 1.759] | 2 | 14.2% [8.7%, 50.4%] | 13.7% [8.7%, 49.9%] | 28.7% [1.6%, 97.8%] | 26.9% [20.9%, 61.3%] | 6/30 |
| Shared rank 2 | RoPE | 1200 | 2.600 [1.974, 3.120] | 1.224 [0.469, 1.753] | 2 | 20.2% [9.3%, 50.2%] | 21.2% [9.5%, 51.0%] | 32.9% [1.4%, 100.0%] | 35.7% [21.2%, 69.4%] | 12/30 |
| Shared rank 2 | Additive sinusoids | 120 | 2.450 [2.016, 3.019] | 0.725 [0.415, 1.283] | 6 | 21.4% [11.3%, 42.7%] | 22.3% [12.6%, 43.7%] | 77.2% [35.0%, 99.8%] | 54.1% [32.6%, 70.8%] | 9/30 |
| Shared rank 2 | Additive sinusoids | 1200 | 2.450 [2.016, 3.019] | 0.416 [0.288, 0.720] | 6 | 36.6% [24.8%, 49.5%] | 37.6% [25.6%, 50.4%] | 97.0% [70.5%, 100.0%] | 71.1% [54.9%, 79.7%] | 28/30 |
| Independent rank 2 | RoPE | 120 | 2.690 [1.991, 3.339] | 0.639 [0.394, 1.439] | 7 | 35.0% [11.7%, 49.6%] | 36.8% [12.4%, 49.2%] | 63.7% [35.3%, 95.5%] | 59.2% [27.3%, 71.4%] | 24/30 |
| Independent rank 2 | RoPE | 1200 | 2.690 [1.991, 3.339] | 0.351 [0.288, 0.859] | 7 | 46.8% [25.8%, 50.2%] | 47.5% [27.3%, 51.0%] | 94.6% [58.4%, 98.4%] | 74.7% [48.8%, 79.6%] | 30/30 |
| Independent rank 2 | Additive sinusoids | 120 | 2.439 [2.142, 3.060] | 0.635 [0.421, 1.365] | 7 | 28.6% [17.4%, 47.5%] | 30.7% [18.5%, 47.1%] | 72.6% [41.2%, 97.0%] | 61.0% [28.3%, 71.4%] | 24/30 |
| Independent rank 2 | Additive sinusoids | 1200 | 2.439 [2.142, 3.060] | 0.335 [0.293, 0.588] | 7 | 46.7% [34.9%, 49.8%] | 47.5% [36.7%, 50.6%] | 95.3% [83.1%, 99.9%] | 76.5% [60.4%, 79.4%] | 30/30 |
| Full rank | RoPE | 120 | 2.949 [2.046, 3.381] | 0.494 [0.341, 0.731] | 7 | 41.5% [22.9%, 49.0%] | 42.0% [21.8%, 48.4%] | 66.0% [43.9%, 99.7%] | 66.5% [52.7%, 75.2%] | 30/30 |
| Full rank | RoPE | 1200 | 2.949 [2.046, 3.381] | 0.304 [0.281, 0.329] | 7 | 48.2% [44.5%, 50.2%] | 48.9% [45.2%, 51.0%] | 95.5% [85.7%, 100.0%] | 78.5% [76.5%, 80.1%] | 30/30 |
| Full rank | Additive sinusoids | 120 | 2.265 [1.836, 3.427] | 0.621 [0.329, 1.053] | 7 | 24.7% [17.1%, 48.9%] | 25.2% [16.3%, 48.7%] | 81.4% [32.1%, 95.7%] | 60.6% [38.7%, 76.3%] | 18/30 |
| Full rank | Additive sinusoids | 1200 | 2.265 [1.836, 3.427] | 0.329 [0.280, 0.471] | 7 | 45.1% [29.8%, 50.1%] | 45.9% [30.2%, 51.0%] | 98.2% [75.6%, 100.0%] | 76.6% [68.7%, 80.2%] | 27/30 |

## Interpretation and limits

With RoPE, the shared rank-2 arm had hidden-state rank 2 across the tested configurations. Both the independent rank-2 and full-rank arms had rank 7 across the seven distinct prefixes. The shared row space, as well as individual matrix ranks, matters in this example.

The three runs per initialization are repeated measurements over closely spaced seeds from a linear congruential generator. They are not 30 independent initializations. For example, at 120 epochs with additive sinusoids, the independent-rank-2 arm reached both targets in the top two in 24/30 runs and the full-rank arm in 18/30. In this case all three shuffles agree within each initialization, so the counts correspond to 8/10 and 6/10 initializations. These results describe this seed panel and corpus. They do not establish general superiority of one initialization family.

## Reproduce

From the repository root with Node.js 22:

```sh
study_output=$(mktemp -d)
node scripts/transformer_initialization_study.mjs . "$study_output"
```

The script writes the report and per-run CSV to the selected directory. It reads the course module and runs isolated in-memory variants. Earlier standalone experiments used a previous course module and are historical baselines. Use this script for the current reproducible study.

Course math module SHA-256: `825b46dc7432a9a5d3f706a86628b1df992a453953658320696ac1d2b172bec0`.
