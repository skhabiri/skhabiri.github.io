---
layout: post
title: "What Happens When You Change One Thing? Testing Four ML Results"
subtitle: Reproducing each result with the authors' code, then running it again with one change
tags: [Machine Learning, Reproducibility, AI Agents, Benchmarking]
share-img: https://skhabiri.com/assets/img/post11/post11_what_results_depend_on.png
hide-from-home: true
comments: false
---

By Shawn Khabiri

A headline number in an ML paper rests on choices around it: which baseline it is compared with, which settings were used, and how the arithmetic is done. Those choices are easy to miss when reading and usually easy to test with the code.

In the first two weeks of December I tested four results from recent papers this way. The four claims come from a public list in which each claim is paired with a written criterion for what would count as the claim not holding. All four results reproduced with the authors' own code. Each one also turned out to depend on a specific choice, and under its written criterion none of the four held as stated. This article walks through what each paper reported, what I measured, and what the result depends on.

<img src="../assets/img/post11/post11_what_results_depend_on.png" alt="Four ML results as reported and after one change: the baseline, the network, baseline tuning and the run settings" />

None of these papers has a bad idea at its core, and each claim does hold somewhere. Each section says where.

## How the tests were set up

Three rules applied to every paper.

- **The pass/fail rule was written before any run.** Each plan states the claim, the criterion, the settings and the exact test. If the rule changed later, the change was written down as a dated amendment before the run it applied to.
- **The authors' own code, unedited.** Where I needed a wrapper or a fix, it lives in a separate file, and the diff is published.
- **Every setting is reported, including the ones where the claim holds.** A test that hides the settings where a claim holds is not worth much.

Each entry has one script that reproduces the result from scratch, with pinned dependencies and the full logs of every run, failed ones included.

## 1. A speedup that depends on the baseline

**Paper:** Massively Parallel Exact Inference for Hawkes Processes (arXiv 2604.01342).

**Claim:** a GPU prefix-scan method is about 100x faster per epoch than the sequential recurrence on a 64-core CPU (0.45 s vs. 45 s at N ≈ 262,000 events). The criterion says the claim does not hold if the speedup over a well-implemented sequential recurrence is below about 10x, or if its gradients differ from the sequential ones by more than float32 round-off.

The GPU time reproduced: 0.47 s per epoch on an A100. The difference comes from the baseline. The authors' sequential baseline is a per-event Python loop, and the "64-core" run uses one thread, because the line that would use 64 cores is commented out in their pipeline. I wrote the same recurrence compiled with numba, checked its losses and gradients against a float64 reference, and timed it on one thread of the same machine.

| N = 262,144 events | Time per epoch |
|---|---|
| Authors' Python loop | 85.2 s |
| Compiled recurrence, 1 CPU thread | 0.444 s |
| GPU method (A100) | 0.468 s |

Against the compiled baseline, the GPU method is 0.95–1.15x on an A100 and 2.2–2.6x on an H100. The authors' newer CUB backend reaches 2.4–3.1x and 5.8–7.4x. These are below the criterion's 10x.

The second point is numerical. The gradient with respect to the decay rate γ is computed from absolute event times: two terms that both grow with time are subtracted, and in float32 their small difference is lost. The error is 7e-3 to 1.1 between N = 100 and N = 1,000,000 events, against the paper's bound of 1e-4, and 36 at N = 10 million. A simple test confirms the cause: adding a constant to every event time leaves the true gradient unchanged but raises the error 100 to 10,000 times. A recurrence that carries the time since each event stays at round-off. The authors' own check could not see this, because their reference implementation uses the same formula.

**What it depends on:** the baseline, and float32 precision in one gradient.

## 2. A result that depends on the network

**Paper:** The Multi-Block DC Function Class: Theory, Algorithms, and Applications (arXiv 2604.17560).

**Claim:** on a CIFAR-10 MLP, the proposed optimizer SBDC reaches about 54% test accuracy after 50 epochs, against about 50% for SGD. The criterion names the network: 3072-256-128-64-10.

The claim list said no code was available. The paper's OpenReview supplementary has a notebook with saved outputs, and running it reproduces the first epochs of those outputs to the printed digits. The notebook trains a different network: 3072-1024-128-10. On that network the claim holds: the authors' saved result for SBDC is 54.18%, and SGD with a tuned step size reaches 50.59% in my runs.

On the network the paper states, the order reverses.

| Stated network, 10 seeds | Test accuracy |
|---|---|
| SBDC, the paper's settings | 36.70% (3 of 10 runs diverge) |
| SGD, the paper's step size | 47.24% |
| SGD, step size chosen on validation data | 49.98% |

The diverged runs train normally until epochs 41–49, then the loss jumps to 1e7–1e12 within one or two epochs. Paired seed by seed, SBDC is 13.28 points behind tuned SGD. Even if the diverged runs are dropped, tuned SGD is still ahead. SBDC also costs 151 times as many backward passes as SGD per run, which an equal-epoch comparison does not show.

The architecture in the appendix may simply be a typo. In that case the result stands as "the claim holds for the network in the notebook, which the paper does not describe."

**What it depends on:** which network is used. The paper and the notebook name different ones.

## 3. A gap that depends on how the baseline is tuned

**Paper:** Beyond Low-Pass Dynamics: Frequency-Selective Spiking Reservoirs with Resonant Neurons (arXiv 2610.37906).

**Claim:** on sequential MNIST, a reservoir of resonant (HRF) neurons reaches 93.64%, against 67.00% for an independently tuned reservoir of standard LIF neurons: a gap of 26.6 points. The criterion says the claim does not hold if a comparably tuned LIF reservoir comes within 10 points.

The proposed model reproduces: 93.3–93.5%. The size of the gap comes from the baseline. Reading the code before running anything showed three things.

- The search space for the LIF time constants rarely produces neurons with very different time scales. In a replay of the authors' sampler, the median spread between the slowest and fastest neuron is only 1.74x, and 12 of 100 draws hit a clamp that makes them numerically unstable.
- The selected LIF reservoir is nearly uniform: every time constant sits between 34 and 38.
- One connectivity parameter was searched for the proposed model but held fixed for the baseline.

With a search space that can express mixed time scales, and the same 100-trial random search, the LIF reservoir reaches 84.40%. The proposed model is still ahead, by 9.24 points, which is under the criterion's line of 10. An independent re-run on a CPU gives 9.34.

**What it depends on:** how carefully the baseline is tuned.

## 4. A real advantage, close to the significance threshold

**Paper:** Select-then-differentiate: Solving Bilevel Optimization with Manifold Lower-level Solution Sets (arXiv 2605.09209).

**Claim:** on MNIST data hyper-cleaning with a 60-second budget per method, HG-MS reaches 86.98% against 81.22% for the baseline at 40% label noise, and 80.08% against 73.09% at 60%. The criterion says the claim does not hold if the two methods' 95% intervals over 5 seeds overlap.

This is the closest of the four. HG-MS is ahead on average in every cell I ran. On an H100, the paper's GPU, the means land within 0.7 points of the paper's, and at 40% noise the claim holds as written.

The criterion's test is strict, though: two separate 95% intervals that do not touch. Across 12 pre-registered cells (several GPUs, both noise levels, and the paper's own iteration counts), the intervals separate in 6 and touch in 6. That includes the paper's GPU at 60% noise and the paper's own iteration counts at both noise levels. The pattern fits 5-seed noise around the test's threshold rather than any hardware effect.

The paper and the code also differ on one setting. The paper states 500 validation images. The released code uses 100. With 500, the two methods are level at 40% noise (89.72% vs. 89.51%), and at 60% noise the baseline is ahead.

**What it depends on:** the strictness of the significance test, and the size of the validation set.

## What the four have in common

Three patterns kept coming up.

- **The baseline decides the headline.** Two of the four large gaps came from the comparison point, not the method: an interpreted Python loop in one case, a narrow search space in the other. A claim of the form "X times faster" or "N points better" is only as strong as the effort spent on the thing it is compared with.
- **The paper and the code drift apart.** In two papers, the setting the paper states is not the one the code runs, and the result depends on which you use.
- **Float32 needs care at scale.** A formula that is exact in theory can lose everything in float32 when two large numbers are subtracted. Checking against a reference with the same formula will not catch it. Checking against float64 will.

## Working with an AI agent

I did this work with Claude Code as the main agent. It read the papers and code, wrote the plans and wrappers, ran the experiments and drafted the write-ups. I chose the papers, set the goal and the rules, steered when something looked wrong, ran the cloud GPUs, and checked the results before anything was published. Earlier screening used chat sessions and two Gemini Deep Research reports, which I treated as leads to verify, not as findings.

A few things made this work rather than produce confident nonsense.

- **Rules before runs.** The agent wrote each pass/fail rule into the plan before running, and changes became dated amendments. This removes the temptation to move the goalposts after seeing a number.
- **Reproduce the authors first.** Every test started by matching the paper's own number with the paper's own code. Only after that did a different result count.
- **Keep the failures.** Every run's full log is published, including crashes and stopped attempts. Re-running every entry from a clean copy found one real gap: the HRF entry was missing a data checksum file, so its script failed. That was fixed before submission.
- **Say when you were wrong.** An earlier version of the bilevel write-up said the result depended on GPU speed. A run on the paper's own GPU did not support that, so the page says so.

The full agent sessions are public, with personal data removed, so anyone can check how each result was reached.

## Links

Each write-up has the code, environment, results, logs, and a script that re-runs the test.

- [Hawkes prefix scan (2604.01342)](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/falsify-2604.01342-hawkes)
- [Multi-block DC (2604.17560)](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/falsify-2604.17560-multiblock-dc)
- [HRF-Res (2610.37906)](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/falsify-2610.37906-hrf-res)
- [Bilevel HG-MS (2605.09209)](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/falsify-2605.09209-bilevel-hgms)
- [Agent traces](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/neurips26-mirendil-falsification-traces)

This work was done for the NeurIPS 2026 × ML Intern Repro Hackathon, run by Hugging Face, which supplied the list of claims and criteria. Compute came from an A100 on RunPod, an M1 Pro laptop, and one H100 node on Lor Compute, paid for with Mirendil's hackathon credit. Thanks to Hugging Face and the organizers.

## The short version

- All four results reproduced with the authors' code, and each claim holds somewhere. Each write-up says where.
- Each result depends on one choice: the baseline (a 100x speedup is about 1x against a compiled one), the network (a 3.6-point lead becomes a 13-point deficit on the network the paper states), baseline tuning (a 26.6-point gap is 9.2 with an equally tuned baseline), and the significance test (the intervals separate in half the settings).
- Write the rule before you run, reproduce the authors' number first, and publish every run.

The process used here is now packaged as a standalone tool, [paper-audit](https://github.com/skhabiri/paper-audit). Its example audits were run at reduced scale to check the workflow, so a verdict there can differ from the full audits above.
