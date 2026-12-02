# Shared Skills

`skills/` is the canonical home for repo-local agent skills.

## How To Use

1. Add or update a skill under `skills/<name>/`.
2. Keep the skill entrypoint in `skills/<name>/SKILL.md`.
3. Keep any supporting `references/`, `scripts/`, `templates/`, or `agents/` directories inside that same skill directory.
4. For local discovery, symlink tool-specific skill directories back to this source of truth, for example `.codex/skills -> ../skills` and `.claude/skills -> ../skills`.
5. Do not duplicate skill contents under `.codex/` or `.claude/`; `skills/` remains the only checked-in source of truth.

## Skill index

Skills grouped by what they're for. Each `SKILL.md` frontmatter has the
authoritative `description` + `argument-hint`; the lines below are pointers.

### Data synthesis & training-data lifecycle

The flow from a demand to trained-on multi-turn data. The key abstraction is the
**scenario** (an MDP: state / action / tool environment / reward); a benchmark is
the *eval slice* of a scenario and training data is *reward=1 trajectories
harvested from it*.

| Skill | Use when |
|-------|----------|
| `demand-to-scenario` | Starting from a **fuzzy business / customer demand** (meeting notes, private data). Produces the unified scenario contract everything else derives from. Includes 5 ToB delivery recipes (Teacher selection, Rubric generation, staged iteration, data synthesis, meta-judge). |
| `multi-turn-synth` | Generating **multi-turn agent / tool-call SFT data** from a scenario. Synthesis pipeline design, feasibility gating, reward=1 harvest. **Includes ToB Teacher model selection workflow** (smoke test, quality gates, human comparison). |
| `metric-without-ground-truth` | The scenario's reward is **not verifiable** by exact match. Builds + red-teams a rubric / LLM-as-judge that resists reward hacking. **Includes ToB Rubric builder workflow** (meta-prompting, adversarial bench, frozen-ruler protocol). |
| `synth-eval-repair` | A teacher eval on synthesized data has many `reward=0` — separate data bugs from real model weakness and fix the pipeline + clean data. |

Typical business chain: `demand-to-scenario` → `multi-turn-synth` (with Teacher
selection) → `metric-without-ground-truth` (build Rubric) → train → eval →
`synth-eval-repair` (if needed) → regenerate.

### Benchmark reproduction (research flow)

| Skill | Use when |
|-------|----------|
| `benchmark-requirement-writer` | Reproducing a **public benchmark** with a known leaderboard. Writes the requirement doc + researches target/baseline methods. (For a bespoke client demand, use `demand-to-scenario` instead.) |

### Experiment & repo scaffolding

| Skill | Use when |
|-------|----------|
| `new-experiment` | Create a new self-contained MinT experiment under `experiments/` (eval-first baseline + basic SFT/DPO/GRPO). |
| `new-experiment-plus` | Upgrade an experiment into a research-ready harness (streaming, early-stop, richer traces, long-run operability). |
| `autoresearch-protocol` | Run / bookkeep an experiment's autoresearch line: training-paradigm-agnostic (SFT / RL / DPO / data-synth). One-factor-at-a-time sweep, asset contract (`autoresearch.sh` / `.md` / registry / `results.tsv`), and priors tables (paper-sourced or repo-grounded) that seed a grid. Applies the `AGENTS.md` search rules; complements `new-experiment` (baseline) and `new-experiment-plus` (infra). |
| `project-harness-bootstrap` | Define / bootstrap the repo-level harness for this experiment monorepo. |
| `helper-contract-alignment` | Reconcile same-named shared helpers across experiments / scaffolds / docs without silently changing the contract. |
| `mint-api` | MinT SDK API reference and production training patterns. |
| `paper-experiment-figures` | Draw / redraw publication-ready training & eval figures for papers. |
| `experiment-html-report` | Build a single-file, self-contained **HTML alignment page** (project recap: background, contract, best result, research-line frontier, in-progress) from an experiment's bookkeeping. Complement to `paper-experiment-figures` — that draws vector figures, this builds a scannable status interface. |
