---
layout: post
title: "Paper-audit: Testing the Claims in ML and Computational Research Papers"
subtitle: An open-source tool that has an AI agent read a paper, audit its code, rerun the experiments and test each claim
tags: [Machine Learning, Reproducibility, AI Agents, Open Source]
image: /assets/img/post12_paper_audit_pipeline.png
comments: false
---

By Shawn Khabiri

A result in an ML paper is a claim that one method is faster, more accurate or cheaper than another. Checking a claim properly requires reading the paper, reading the code, rerunning the experiments and then running a fair test. That is days of work per paper, so it rarely gets done.

Paper-audit is a tool I built to do that work with an AI agent. The input is a paper. The agent reads the paper, audits the authors' code, reruns their experiments and tests each claim against a pass/fail rule. It then writes a report with a verdict for each claim.

<img src="../assets/img/post12_paper_audit_pipeline.png" alt="Paper-audit pipeline: paper, four audit levels, report" />

## Audit levels

The four levels are ordered from cheapest to most expensive.

| Level | What it does | Typical cost |
| --- | --- | --- |
| L0 Read | Finds the main claims and the warning signs in the text | Minutes, no compute |
| L1 Code audit | Checks whether the code does what the paper says | Under an hour, no GPU |
| L2 Reproduce | Runs the authors' code and compares the numbers | Hours, maybe a GPU |
| L3 Test | Writes a pass/fail rule for each claim, then runs a fair test | Hours to days |

A run can stop at any level. Each level leaves a file that can be read, corrected or deleted.

## Pass/fail rule

The pass/fail rule is written before any test runs, and later changes are logged as dated amendments. This prevents the test from being adjusted until it gives the answer someone wanted.

In unattended mode a second agent reviews the rule without seeing the first agent's work. The two agents settle every point in a tracked record, in a limited number of rounds. A third agent checks the rule against the reproduced data.

## Safeguards

- The agent never edits the authors' code, so a result is about their method.
- The agent reproduces the authors' numbers before testing anything.
- A claim is marked "not tested" until an L3 test has run. A warning sign is a lead to check and is not counted as a finding.
- The report also lists the settings where a claim holds.
- Every number in the report traces to a result file.

## Run modes and cost

In interactive mode the user approves the plan, the hardware, the cost and the rule. Unattended mode runs with one command and has caps on time and spending. The agent estimates runtime and cost before anything is spent. Compute can be the user's own machine, Google Colab, RunPod or another cloud.

## Limitations

The agent can be wrong, so a report's verdicts should be checked before they are relied on. The tool tests claims that computation can settle. It does not verify proofs, and it runs on Claude Code only.

## Links

The code, a Docker image and six example audits are on GitHub under the MIT license.

- [GitHub repo](https://github.com/skhabiri/paper-audit)
