# Instance binding template: a ToB assistant scenario

Generic worked instance of `demand-to-scenario`, using **placeholder** content
only. Copy this file to `references/<your-project>.md` and re-bind the anchors to
your experiment. **Never** paste client-confidential taxonomy, scores, file
paths, or scenario content into a committed reference — keep those in the
experiment's own (possibly private) docs. See the red line in `SKILL.md`.

## Demand shape (placeholder)

> A customer wants their support assistant to answer questions about
> `domain_A` accurately, and to handle multi-turn guided flows where the user's
> real need is under-specified at first. Inputs: a kickoff meeting recording, a
> requirements doc, real call transcripts, and raw `xlsx`/`csv` knowledge
> exports.

Everything below is the *shape* of the artifacts, not their content.

## Stage 0 — gather & distill (gitignored)

- Raw export → normalized corpus under a gitignored working dir:
  ```
  ref/                         # gitignored — never committed
    raw/<exports>
    cleaned/<NN>_<step>/...     # numbered cleaning pipeline 00→NN
  data/
    train/full.jsonl           # committed only if non-confidential / synthetic
    eval/full.jsonl
  ```
- Distilled row carries provenance back to the raw source. Knowledge base
  atomized into scoring/diagnostic atoms + simulator goals.

## Stage 1 — data audit (the grounding artifact)

A dated audit note (e.g. `artifacts/research/stage1_data_audit_<date>.md`) that
empirically derives, from the *real* distribution:

- topic / sub-topic / situation granularity and counts (placeholder taxonomy:
  `topic → sub_topic → situation`);
- answer granularity: how often the gold answer is **stated** in the KB vs
  **inferred** across atoms;
- single-turn vs multi-turn share;
- the **split rule** justified by the data (e.g. split *within* a `(topic,
  sub_topic)` by paraphrase-angle so eval tests the same knowledge phrased
  differently — zero exact overlap asserted);
- the **knowledge granularity** unit for SFT;
- the **metric** choice + an anti-hacking argument (defer construction to
  `metric-without-ground-truth`).

This note is the closest thing to "requirement → benchmark reasoning" — design
choices cite the audit, not intuition.

## Scenario contract (placeholder schema)

`data/sources.yaml`-style freeze:

```yaml
sources:        # provenance: every split traces to a raw artifact
  - id: kb_v1
    origin: ref/cleaned/04_subset/...   # gitignored
eval_split_rule: "within (topic, sub_topic): hold out paraphrase-angle K"
train_split_rule: "complement of eval; assert zero exact/near-dup across boundary"
primary_metric: eval_judge_score        # see metric-without-ground-truth
```

Row schema (placeholder, per `kind`):

```json
{"id": "...", "kind": "single_turn", "split": "train|eval",
 "scenario": "...", "topic": "...", "sub_topic": "...",
 "question": "...", "gold_answer": "...",
 "instruction": "...", "output": "...",
 "knowledge_atoms": ["..."], "situation_atom_sets": [["..."]]}
```

Multi-turn rows (Stage-3) follow the `multi-turn-synth` trajectory schema; KB
rows carry atoms only.

## Staged plan (placeholder)

| Stage | Adds | Data need | Measured by |
|-------|------|-----------|-------------|
| **1** | single-turn knowledge injection | `data/train/full.jsonl` (QA) | `eval_judge_score` on held-out paraphrase angles |
| **2** | user-simulator + LLM-as-judge | KB goals + judge spec | judge agreement on a labeled probe (≥ threshold) |
| **3** | guided multi-turn SFT/RL | `multiturn_full.jsonl` (converged reward=1 traces) | multi-turn task success |

Each stage is **eval-first**: baseline measured before training.

## Builder conformance (placeholder)

A `build_*_split.py` should *enforce* the contract, not just emit data:

- assert row schema per `kind`;
- assert the split rule + zero-leakage (no item / near-dup crosses the boundary);
- assert every row's provenance resolves to a `sources:` entry.

If a row can't be built grounded, **drop it** (hard-reject) — same no-fabrication
rule as `multi-turn-synth`.

## Re-bind checklist for a new project

1. Replace `domain_A` / `topic·sub_topic·situation` with your placeholder
   taxonomy — still **not** the client's real one in a committed file.
2. Point the gitignored working-dir anchors at your export layout.
3. Write the dated data-audit note in the *experiment* (not the skill).
4. Fill `sources.yaml` + row schema + staged plan; wire the builder conformance
   check.
5. Decide metric verifiability → hand to `metric-without-ground-truth`.
6. Hand multi-turn generation to `multi-turn-synth`; loop eval ⇄
   `synth-eval-repair`.
