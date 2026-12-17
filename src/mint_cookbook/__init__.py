"""mint_cookbook: building blocks and data contracts for training and RL on MinT.

A toolkit, not a framework: pure data types, pure functions and single-call primitives. The training
loop is yours and stays flat in your recipe (see ``docs/architecture.md`` for the contract).

- ``runtime``: the thin ``mind_recursive`` client layer and its offline fake.
- ``render``: prompt formats and response parsing.
- ``rl``: the trajectory contract, stateless rollout collection and the algorithm functions.
- ``eval``: held-out evaluation.
- ``obs``: append-only run artifacts, the timeline and metrics.

Importing this package imports neither ``mind_recursive`` nor ``transformers``.
"""

__version__ = "0.1.0.dev0"
