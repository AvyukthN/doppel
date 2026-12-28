# Doppel

[![CI](https://github.com/AvyukthN/doppel/actions/workflows/ci.yml/badge.svg)](https://github.com/AvyukthN/doppel/actions/workflows/ci.yml)

A framework to analyze large language model evaluation trajectories.

## Motivation
Frameworks like UK AISI's Inspect & Transluce's Docent allow for agent transcript analysis to monitor for eval-awareness, bugs in scaffolding/env, running evals etc. However, no existing tool focuses specifically on identifying patterns of reasoning to uncover agent motivations (or the weaker goal of understanding the reason for agent behaviors).

Inspired by work on Model Forensics (Singh et al. 2026), we propose a generalized protocol to uncover patterns of reasoning and form & validate hypotheses of model motivations.



## Examples
See [`examples/lw_post/README.md`](examples/lw_post/README.md) for a walkthrough of Doppel on the data behind our LessWrong post, with an example script you can run and adapt.
