# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

.PHONY: tests

# Respect the active Conda interpreter; callers may override it explicitly.
LINKER_PYTHON ?= python

DEVICE ?= cpu
E2E_OUTPUT_DIR ?= tests/outputs

test-end-to-end:
	${MAKE} DEVICE=$(DEVICE) test-act-ete-train
	${MAKE} DEVICE=$(DEVICE) test-act-ete-train-resume
	${MAKE} DEVICE=$(DEVICE) test-act-ete-eval
	${MAKE} DEVICE=$(DEVICE) test-diffusion-ete-train
	${MAKE} DEVICE=$(DEVICE) test-diffusion-ete-eval
	${MAKE} DEVICE=$(DEVICE) test-tdmpc-ete-train
	${MAKE} DEVICE=$(DEVICE) test-tdmpc-ete-eval
	${MAKE} DEVICE=$(DEVICE) test-smolvla-ete-train
	${MAKE} DEVICE=$(DEVICE) test-smolvla-ete-eval

test-act-ete-train:
	lerobot-train \
		--policy.type=act \
		--policy.dim_model=64 \
		--policy.n_action_steps=20 \
		--policy.chunk_size=20 \
		--policy.device=$(DEVICE) \
		--policy.push_to_hub=false \
		--env.type=aloha \
		--env.episode_length=5 \
		--dataset.repo_id=lerobot/aloha_sim_transfer_cube_human \
		--dataset.image_transforms.enable=true \
		--dataset.episodes="[0]" \
		--batch_size=2 \
		--steps=4 \
		--eval_freq=2 \
		--eval.n_episodes=1 \
		--eval.batch_size=1 \
		--save_freq=2 \
		--save_checkpoint=true \
		--log_freq=1 \
		--wandb.enable=false \
		--output_dir=$(E2E_OUTPUT_DIR)/act/

test-act-ete-train-resume:
	lerobot-train \
		--config_path=$(E2E_OUTPUT_DIR)/act/checkpoints/000002/pretrained_model/train_config.json \
		--resume=true

test-act-ete-eval:
	lerobot-eval \
		--policy.path=$(E2E_OUTPUT_DIR)/act/checkpoints/000004/pretrained_model \
		--policy.device=$(DEVICE) \
		--env.type=aloha \
		--env.episode_length=5 \
		--eval.n_episodes=1 \
		--eval.batch_size=1

test-diffusion-ete-train:
	lerobot-train \
		--policy.type=diffusion \
		--policy.down_dims='[64,128,256]' \
		--policy.diffusion_step_embed_dim=32 \
		--policy.num_inference_steps=10 \
		--policy.device=$(DEVICE) \
		--policy.push_to_hub=false \
		--env.type=pusht \
		--env.episode_length=5 \
		--dataset.repo_id=lerobot/pusht \
		--dataset.image_transforms.enable=true \
		--dataset.episodes="[0]" \
		--batch_size=2 \
		--steps=2 \
		--eval_freq=2 \
		--eval.n_episodes=1 \
		--eval.batch_size=1 \
		--save_checkpoint=true \
		--save_freq=2 \
		--log_freq=1 \
		--wandb.enable=false \
		--output_dir=$(E2E_OUTPUT_DIR)/diffusion/

test-diffusion-ete-eval:
	lerobot-eval \
		--policy.path=$(E2E_OUTPUT_DIR)/diffusion/checkpoints/000002/pretrained_model \
		--policy.device=$(DEVICE) \
		--env.type=pusht \
		--env.episode_length=5 \
		--eval.n_episodes=1 \
		--eval.batch_size=1

test-tdmpc-ete-train:
	lerobot-train \
		--policy.type=tdmpc \
		--policy.device=$(DEVICE) \
		--policy.push_to_hub=false \
		--env.type=pusht \
		--env.episode_length=5 \
		--dataset.repo_id=lerobot/pusht_image \
		--dataset.image_transforms.enable=true \
		--dataset.episodes="[0]" \
		--batch_size=2 \
		--steps=2 \
		--eval_freq=2 \
		--eval.n_episodes=1 \
		--eval.batch_size=1 \
		--save_checkpoint=true \
		--save_freq=2 \
		--log_freq=1 \
		--wandb.enable=false \
		--output_dir=$(E2E_OUTPUT_DIR)/tdmpc/

test-tdmpc-ete-eval:
	lerobot-eval \
		--policy.path=$(E2E_OUTPUT_DIR)/tdmpc/checkpoints/000002/pretrained_model \
		--policy.device=$(DEVICE) \
		--env.type=pusht \
		--env.episode_length=5 \
		--env.observation_height=96 \
        --env.observation_width=96 \
		--eval.n_episodes=1 \
		--eval.batch_size=1


test-smolvla-ete-train:
	lerobot-train \
		--policy.type=smolvla \
		--policy.n_action_steps=20 \
		--policy.chunk_size=20 \
		--policy.device=$(DEVICE) \
		--policy.push_to_hub=false \
		--env.type=aloha \
		--env.episode_length=5 \
		--dataset.repo_id=lerobot/aloha_sim_transfer_cube_human \
		--dataset.image_transforms.enable=true \
		--dataset.episodes="[0]" \
		--batch_size=2 \
		--steps=4 \
		--eval_freq=2 \
		--eval.n_episodes=1 \
		--eval.batch_size=1 \
		--save_freq=2 \
		--save_checkpoint=true \
		--log_freq=1 \
		--wandb.enable=false \
		--output_dir=$(E2E_OUTPUT_DIR)/smolvla/

test-smolvla-ete-eval:
	lerobot-eval \
		--policy.path=$(E2E_OUTPUT_DIR)/smolvla/checkpoints/000004/pretrained_model \
		--policy.device=$(DEVICE) \
		--env.type=aloha \
		--env.episode_length=5 \
		--eval.n_episodes=1 \
		--eval.batch_size=1

# Standalone Conda + ROS 2 Jazzy workflow.
CONDA_ENV ?= $(or $(LINKER_CONDA_ENV),$(filter-out base,$(CONDA_DEFAULT_ENV)),linker-lerobot)
# Blank means use the selected environment's saved profile. An explicit PROFILE
# is an override; do not replace a persisted core installation with full.
PROFILE ?=
LINKER_RUN_ENV = LINKER_CONDA_ENV='$(CONDA_ENV)' $(if $(strip $(PROFILE)),LINKER_PROFILE='$(PROFILE)' _LINKER_OVERRIDE_PROFILE_SET=1 _LINKER_OVERRIDE_PROFILE='$(PROFILE)')

.PHONY: conda-setup conda-check ros-build web-build test-linker

conda-setup:
	$(LINKER_RUN_ENV) bash scripts/setup_conda.sh $(if $(strip $(PROFILE)),--profile '$(PROFILE)')

conda-check:
	$(LINKER_RUN_ENV) bash -c 'source scripts/activate_linker.sh && linker-lerobot-check --strict --profile "$$LINKER_PROFILE" --ros'

ros-build:
	$(LINKER_RUN_ENV) bash -c 'source scripts/activate_linker.sh && bash scripts/setup_ros2_msgs.sh --profile "$$LINKER_PROFILE" --workspace "$$LINKER_ROS_WORKSPACE"'

web-build:
	$(LINKER_RUN_ENV) bash -c 'source scripts/activate_linker.sh && npm --prefix web ci && npm --prefix web run build'

test-linker: web-build
	$(LINKER_RUN_ENV) bash -c 'source scripts/activate_linker.sh && LINKER_STRICT_TESTS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(LINKER_PYTHON) -m pytest -p pytest_timeout --timeout=120 tests/linker -q -p no:cacheprovider'

.PHONY: standalone-check test-core
standalone-check:
	$(LINKER_PYTHON) scripts/check_standalone.py

test-core:
	$(LINKER_RUN_ENV) bash -c 'source scripts/activate_linker.sh && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(LINKER_PYTHON) -m pytest -p pytest_timeout --timeout=120 tests/linker/test_core_profile.py tests/linker/test_standalone_install.py tests/linker/test_standalone_gate.py -q'

.PHONY: quality
quality:
	$(LINKER_RUN_ENV) bash -c 'source scripts/activate_linker.sh && $(LINKER_PYTHON) scripts/check_quality.py'

.PHONY: policy-test-deps test-policy
policy-test-deps:
	$(LINKER_RUN_ENV) bash -c 'source scripts/activate_linker.sh && $(LINKER_PYTHON) scripts/policy_environment.py test-deps'

test-policy:
	$(LINKER_RUN_ENV) bash -c 'source scripts/activate_linker.sh && CUDA_VISIBLE_DEVICES="" LEROBOT_TEST_DEVICE=cpu PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(LINKER_PYTHON) -m pytest -p pytest_timeout --timeout=120 tests/linker/test_pi05_inference.py tests/linker/test_pi05_service.py tests/linker/test_pi05_native_alignment.py tests/linker/test_policy_session.py tests/async_inference/test_policy_server.py tests/async_inference/test_robot_client.py -q -p no:cacheprovider'
