---
layout: post
title: "Paper-audit: Testing the Claims in ML and Computational Research Papers"
subtitle: An open-source tool that has an AI agent read a paper, audit its code, rerun the experiments and test its claims
tags: [Machine Learning, Reproducibility, AI Agents, Open Source]
share-img: https://skhabiri.com/assets/img/post12_paper_audit_share.png
comments: false
---

By Shawn Khabiri

A result in an ML paper is a claim that one method is faster, more accurate or cheaper than another. Checking a claim properly requires reading the paper, reading the code, rerunning the experiments and then running a fair test. That is days of work per paper, so it rarely gets done.

Paper-audit is a tool I built to do that work with an AI agent. The input is a paper. The agent reads the paper, audits the authors' code, reruns their experiments and tests claims against a pass/fail rule written before the test. It then writes a report with a verdict for each claim: holds, does not hold, inconclusive or not tested.

<img src="../assets/img/post12_paper_audit_overview.png" alt="Infographic titled I built an agent that audits ML papers. Left: a sample report, not a real audit, showing the four verdicts a claim can get. Right: three design choices and the four audit levels. Bottom: the first two levels cost about $4 to $9 in API terms on the test papers, and the agent can be wrong." style="max-width: 540px; width: 100%; display: block; margin: 0 auto;" />

## Audit levels

The four levels are ordered from cheapest to most expensive.

| Level | What it does | Typical cost |
| --- | --- | --- |
| L0 Read | Finds the main claims and the warning signs in the text | Minutes, no compute |
| L1 Code audit | Checks whether the code does what the paper says | Under an hour, no GPU |
| L2 Reproduce | Runs the authors' code and compares the numbers | Hours, maybe a GPU |
| L3 Test | Writes a pass/fail rule for each claim, then runs a fair test | Hours to days |

A run can stop at any level. Each level leaves a file that can be read, corrected or deleted.

<img src="../assets/img/post12_paper_audit_pipeline.png" alt="Paper-audit pipeline: paper, four audit levels, report" />

## What I designed

The parts I designed are the controls that let a reader check a result: the pass/fail rule, the review of that rule, and the safeguards around a run. The next two sections describe them.

## Pass/fail rule

The pass/fail rule is written before any test runs, and later changes are logged as dated amendments. This prevents the test from being adjusted until it gives the answer someone wanted.

In interactive mode a person approves the rule. In unattended mode a second agent reviews the rule without seeing the first agent's work. The two agents settle every point in a tracked record, in a limited number of rounds. A third agent checks the rule against the reproduced data.

## Safeguards

- The agent never edits the authors' code, so a result is about their method.
- The agent reproduces the authors' numbers before testing anything.
- A claim is marked "not tested" until an L3 test has run. A warning sign is a lead to check and is not counted as a finding.
- The report also lists the settings where a claim holds.
- Every number in the report traces to a result file.

## Run modes and cost

In interactive mode the user approves the plan, the hardware, the cost and the rule. Unattended mode runs with one command and has caps on time and spending. The agent estimates runtime and cost before anything is spent. Compute can be the user's own machine, Google Colab, RunPod or another cloud.

On the test papers, a read plus code audit with its report cost about $4 to $9 in API terms.

## Limitations

The agent can be wrong, so a report's verdicts should be checked before they are relied on. A report is a list of leads to check. It is not proof that a paper is wrong.

The tool tests claims that computation can settle. It does not verify proofs, and it runs on Claude Code only.

The six example audits in the repo were run to test the workflow. They are not published reviews, and they have not been reviewed by the papers' authors.

## Links

The code, a Docker image and six example audits are on GitHub under the MIT license.

- [GitHub repo](https://github.com/skhabiri/paper-audit)
