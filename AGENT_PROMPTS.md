# Agent Prompts

This file is meant to be pasted into a terminal coding agent such as Codex or Claude Code.
It exists so the agent can start from the actual `mint-cookbook` contract instead of guessing the workflow from scratch.
The goal is to help the agent quickly enter the right experiment directory, read the right local docs, run `uv sync`, and follow the standard `--dry-run` then `--eval-only` path with minimal back-and-forth.
These prompts assume the agent can read files, run shell commands, and report concrete evidence instead of asking the user to run commands manually.

Repo scope to state explicitly in prompts:

- `mint-cookbook` is a paper-and-method reproduction monorepo built around Mint
- maintained algorithm families currently include eval-first benchmark runs plus experiment-local `SFT`, `DPO`, and `GRPO` lines
- environment setup is experiment-local: run `uv sync` inside `experiments/<name>/`
- the repo root does not provide one shared `requirements.txt` or one shared Python environment
- Mint currently does not support multimodal inputs in this cookbook mainline, so if the requested task depends on image or multimodal inputs, the agent should stop and say that this path is not supported yet

## Prompt 1: Run An Existing Experiment

Paste and edit the placeholders:

```text
You are in the `mint-cookbook` repo. I want you to run and inspect the existing experiment `experiments/<name>`.

Work in this order:

1. Read the repo-root `AGENTS.md`, then repo-root `PROMPT.md` if present.
2. Enter `experiments/<name>/`.
3. Read local `AGENTS.md`, then local `PROMPT.md` if present, then `README.md`, `data/README.md` if present, and `train.py`.
4. Treat the experiment directory as the only environment root. Do not assume the repo root is a Python project. Run `uv sync` inside `experiments/<name>/`.
5. Before changing anything, tell me:
   - what benchmark or eval contract this experiment is actually anchored on
   - the canonical `--dry-run` command
   - the canonical `--eval-only` command
   - the canonical training command or `autoresearch.sh` path if training is wrapper-driven
   - what local data files or download/materialization steps are required
   - whether a local `.env` is needed for live MinT-backed runs
6. Then execute the smallest safe validation path yourself instead of asking me to run commands:
   - first `uv sync`
   - then the documented `--dry-run` path
   - then the documented `--eval-only` path if it is feasible with the local data and environment
   - only run training if I explicitly asked for training, or if the experiment README makes a short smoke training run part of the standard validation path
7. If a command fails, inspect the actual failure and explain whether it is:
   - missing environment or credentials
   - missing local data
   - a code or dependency problem
   - a runtime or backend problem
8. Do not ask me to paste command output back to you. Run the commands yourself and summarize the evidence.

Hard constraints:

- Assume this repo is text-only. Do not invent multimodal or image-input support.
- Do not silently adapt image data, image paths, or arbitrary local files into the experiment schema.
- Do not install dependencies at the repo root.
- Do not import helpers from sibling experiments.
- Do not rewrite the experiment before you have shown me the current runnable path.

Output format:

- First, a short summary of what this experiment does and what algorithm family it uses.
- Then, the exact commands you ran.
- Then, what succeeded, what failed, and the concrete next step.
- If you changed files, list them and explain why.
```

## Prompt 2: Add A New Experiment

Paste and edit the placeholders:

```text
You are in the `mint-cookbook` repo. I want you to design and then create a new experiment at `experiments/<name>`.

Initial idea:

<one-paragraph problem statement>

Known references, if any:

<paper / benchmark / upstream repo / dataset names or links>

What is already decided:

<preferred base model / target metric / available data / expected method / or "unknown">

What I need from you:

First define the concrete experiment requirement package in cookbook terms. Only after that package is explicit and coherent should you scaffold code and docs.

The requirement package must cover:

- experiment goal: what this experiment is trying to reproduce or measure
- benchmark anchor: the exact eval dataset or benchmark contract that will be the reportable target
- task type: what kind of text task this is
- eval contract: what one row looks like, how prompts are rendered, how outputs are graded, and what the primary metric is
- train contract: whether training exists, what train data is used, and how it is kept separate from eval data
- method choice: eval-only, SFT, DPO, or GRPO, with the reason this choice fits the benchmark
- data layout: whether this experiment should use `data/eval/` plus `data/train/`, or a documented multi-dataset family layout under `data/`
- runtime needs: whether live MinT access is required for validation, and what can be validated with `--dry-run`
- wrapper policy: whether this experiment should ship `autoresearch.sh` and `autoresearch.md` now, or stay benchmark-only first
- reportable result shape: which `METRIC name=value` lines matter and what counts as a real checked result

Do not jump straight into writing files from an underspecified idea. If key parts of the requirement package are missing, infer only what the repo architecture clearly supports and state the remaining uncertainty explicitly.

Work in this order:

1. Read repo-root `AGENTS.md`, repo-root `PROMPT.md` if present, `experiments/README.md`, `scaffolds/README.md`, and `scaffolds/single_file_experiment/README.md`.
2. Read `scaffolds/profiles/eval.md` first.
3. Only if the requirement package really needs training, read exactly one of:
   - `scaffolds/profiles/sft.md`
   - `scaffolds/profiles/dpo.md`
   - `scaffolds/profiles/grpo.md`
4. Produce a short experiment spec before creating files. The spec must name:
   - experiment name
   - benchmark anchor
   - primary metric
   - target method
   - expected local data layout
   - whether `autoresearch` exists in v1
   - what the first validation commands will be
5. If the idea is still too vague after reading the repo contract, stop at the spec stage and say exactly what is missing.
6. If the spec is coherent, scaffold the new experiment under `experiments/<name>/` in the repo's current contract.

When scaffolding, the default file set should include:

- `README.md`
- `AGENTS.md`
- `pyproject.toml`
- `train.py`
- `data/sources.yaml`
- local data scripts or placeholders under `data/`
- `autoresearch.sh` and `autoresearch.md` only if the requirement package says this experiment should ship a maintained wrapper line now

Document split:

- `README.md` is for humans: what this experiment is, how to run it, what data it uses, what the benchmark anchor is, and what the current result status means
- `AGENTS.md` is for agents: benchmark anchors, canonical commands, wrapper semantics, eval/train manifest meaning, sharp edges, and experiment-specific reporting or eval discipline
- keep them aligned; do not let `README.md` and `AGENTS.md` describe different benchmark anchors, commands, or wrapper meanings

Keep the first version eval-first:

- define the benchmark anchor clearly
- wire up `--dry-run`
- wire up `--eval-only`
- only then add training logic if the chosen method requires it

Use `uv sync` inside the new experiment directory and run the smallest real validation path yourself.
If data is missing, create the documented local data pipeline shape and make the missing step explicit in `README.md`. Do not hide missing data behind fake success.

Required design constraints:

- build it in the current `mint-cookbook` style
- keep the runtime single-file as `experiments/<name>/train.py`
- keep the experiment self-contained
- make the experiment runnable by the agent without relying on a repo-root Python environment
- follow the shared single-file `train.py` shape already used by maintained experiments
- reuse scaffold naming and control-flow patterns instead of inventing a new local style
- keep benchmark-specific prompts, graders, reward logic, and dataset mapping local to the new experiment
- do not import code from sibling experiments
- do not assume multimodal support; if the task requires image or multimodal inputs, stop and say that Mint does not currently support that experiment shape in this cookbook mainline
- do not add fallback behavior that changes semantics when required fields or files are missing; fail fast and report the missing contract

Before you finish, show me:

- the experiment spec you settled on
- the benchmark anchor
- the exact `uv sync` command
- the exact `--dry-run` command
- the exact `--eval-only` command
- the exact training command if training was added
- whether `autoresearch` was included and why
- which files you created and which parts are scaffold-level versus experiment-specific
- how `README.md` and `AGENTS.md` were kept aligned while still serving different audiences
- what you verified locally and what still depends on external data or MinT access
```
