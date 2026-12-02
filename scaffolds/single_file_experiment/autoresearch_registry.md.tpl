# Autoresearch Registry

Tracked attempt index for the maintained search line.
This file is an index, not a process diary.
Detailed process evidence belongs in `artifacts/research/`.
`LOCAL.md` is optional private scratch space, not a tracked evidence layer.

## Entry schema

Each entry should state:

- `version`
- `family`
- `change`
- `why`
- `hypothesis`
- `evidence_class`
- `status`
- `result`
- `decision`
- `artifact_pointer`

## Attempts

Template for new entries:

```md
### YYYY-MM-DD attempt N: `vN_family`

- `version`: `vN`
- `family`: `family_name`
- `change`: what changed in this run
- `why`: why this was the next experiment
- `hypothesis`: expected improvement and why
- `evidence_class`: proxy search / benchmark confirmation / runtime control / recovery path
- `status`: completed / aborted / crashed
- `result`: key observations and metric movement
- `decision`: keep / reference / discard / crash / abort, with reason
- `artifact_pointer`: run directory, eval artifact, or analysis note
```
