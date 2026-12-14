# hxdoit/lerobot TD3+BC provenance

Reference: [hxdoit/lerobot](https://github.com/hxdoit/lerobot), a public fork of
[huggingface/lerobot](https://github.com/huggingface/lerobot). Branches and commits
(retrieved 2026-11-24):

- `td3_bc`: `320c16728345c6a5b2fd8b4abbc8db912cddf51f` (2026-01-26)
- `td3_bc_online`: `24ed68688d9fb52f83475fdf9c344af7fcc74a78` (2026-01-29)

License: Apache-2.0. The fork's `LICENSE` is byte-identical to the root [`LICENSE`](../../LICENSE)
of this repository; the fork carries no NOTICE file. Upstream LeRobot attribution is recorded in
[upstream/README.md](../upstream/README.md).

Adapted components (lines retained from the fork beyond the LeRobot v0.6.1 baseline):

- `src/lerobot/policies/sac/modeling_sac.py`: deterministic TD3 actor with target network,
  target policy smoothing, TD3+BC actor loss with Q-normalized weight, and distributional
  (C51-style) critic head and projected critic loss.
- `src/lerobot/rl/learner.py`: actor/critic optimizer setup and update cadence, `q_predict` logging.
- `src/lerobot/rl/actor.py`, `src/lerobot/rl/gym_manipulator.py`,
  `src/lerobot/teleoperators/keyboard/teleop_keyboard.py`: intervention flag propagation.
- `src/lerobot/policies/sac/reward_model/modeling_classifier.py`: ImageNet image normalization.
- `src/lerobot/rl/queue.py`: `queue.Empty` import.

The SO-100 two-stage tutorial, including its stage 1/stage 2 configs and scripts, is not included in
this public snapshot; it remains in the private release record.

No model weights or datasets from the fork are included.
