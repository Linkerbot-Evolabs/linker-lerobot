# Evo-RL RECAP provenance

Reference: [MINT-SJTU/Evo-RL](https://github.com/MINT-SJTU/Evo-RL), commit
`ec9842d8a8dd0371b4b50021547552e4608ec5ee` (retrieved 2026-11-06).
License: Apache-2.0; an unmodified copy is included in `LICENSE`.
Linker base: `linker-bot/linker-lerobot` main,
`6e05b9c03114a49511243ef310dc3ce85f904bbb`.

Adapted components:

- `src/lerobot/values/pistar06/*`, value/reward/training configs and value tests:
  distributional visual/language value estimation and normalized Monte Carlo targets.
- `src/lerobot/values/rewards.py`, episode label validation:
  legacy success/failure targets and optional successful-episode time/takeover costs.
- `src/lerobot/scripts/lerobot_value_train.py`: Accelerator training/checkpoint lifecycle.
- Upstream `lerobot_value_infer.py`: n-step advantage, per-task quantile indicators,
  human intervention positive override; rewritten as `rl/recap.py` and a local sidecar CLI.
- Upstream `rl/acp_tags.py`, `rl/acp_hook.py`: positive/negative task vocabulary and
  indicator dropout; integrated into a serialized pi0.5 processor.

Changes for this repository:

- Keep pi0.5 architecture, flow loss and numerical alignment unchanged. RECAP is optional.
- Store annotations outside source datasets and verify their hash and frame identities.
- Persist training reward scales; require episode labels rather than silently declaring failures.
- Reject incomplete episodes, missing training weights, invalid labels and conflicting reward settings.
- Load only the SigLIP vision tower to avoid unused text parameters in distributed training.
- No upstream robot drivers, HIL control loops, model weights, datasets, or project-wide dependency
  replacements are imported. No upstream full pi\*0.6 policy architecture is claimed.

See [the RECAP tutorial](../../docs/tutorials/04-recap-dagger.md) and [technical documentation](../../docs/technical/recap.md) for commands and validation limits.
