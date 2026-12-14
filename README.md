# Linker LeRobot

**Train and deploy a π0.5 action policy for robot arms and dexterous hands.**

[中文](README.zh-CN.md) · [Examples](examples/README.md) · [Documentation](docs/README.md)

Linker LeRobot connects a browser-based demonstration workbench to one π0.5 action student. A dataset carries camera views, joint order, units and action definitions into training. The same hardware contract is checked again when you deploy the student.

## From demonstrations to a policy

1. **Check the workflow.** [Install the core profile](#installation) and [try the mock workbench](#try-the-workbench). Mock checks the recording and export path. It does not provide demonstrations for a physical task.
2. **Train the baseline.** [Collect and validate](docs/tutorials/01-setup-and-deploy.md#8-校验训练集) matching LeRobot v3 data. In the separate [model environment](docs/tutorials/01-setup-and-deploy.md#9-模型训练), supply the student checkpoint and tokenizer. Start with `pi05`, `RTC_DELAY=0` and RECAP off.
3. **Evaluate the student.** Reload the checkpoint offline with held-out observations. On the target station, verify the contract and run [read-only shadow inference](docs/tutorials/01-setup-and-deploy.md#115-只读检查与-shadow) before testing motion. Record every attempt, including failures and human takeovers.

| Optional mechanism                         | Training                                                                                                                                                                                                                                                      | Deployment                                                                                                                              |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| [SLA](docs/technical/sla-pi05.md)          | `sla_pi05` adds spatial supervision to the same student. [Cache teacher features](examples/training/cache_sla.py) using separately obtained teacher code and weights, then [train offline](examples/training/train_sla.sh) with RTC and RECAP off by default. | The checkpoint loads the projection head, but action sampling runs neither the head nor the teacher.                                    |
| [RTC](docs/technical/train-rtc.md)         | Prefix training leaves the executed prefix clean and computes loss on the suffix.                                                                                                                                                                             | RPC supports `guided` without prefix training and `trained` with a positive `rtc_training_max_delay`. Local inference runs without RTC. |
| [RECAP](docs/tutorials/04-recap-dagger.md) | Use complete outcomes, intervention annotations and a value model to prepare per-frame advantage labels.                                                                                                                                                      | A RECAP-enabled checkpoint supplies the positive advantage condition in the prompt. No value model runs in the action loop.             |

[Compare task outcomes](examples/training/ablations.md) with the [summary script](examples/training/summarize_ablations.py): baseline, SLA, RTC and RECAP on the same task and data, plus a matched SLA loss-weight comparison (0 vs 0.5). No controlled hardware success rates are reported here.

**Validation scope.** Software tests cover configuration, mock workflows and selected model paths. A real checkpoint still needs offline validation with matching data and weights. Shadow uses live sensors without commanding motion; only trials on a particular station measure task performance. The fork retains other policies from [Hugging Face LeRobot 0.6.1](docs/development/upstream.md) without claiming Linker hardware validation for them.

## Architecture

![Linker LeRobot layered architecture: hardware (including the Linker ETG data glove) and vendor drivers, ROS 2 access, data collection with demonstrations and DAgger, model training with π0.5 alignment, RTC and RECAP, and inference deployment with a DAgger loop](media/showcase/architecture-en.svg)

The diagram runs from the hardware layer and device drivers through the ROS 2 access boundary, the collection workbench, model training and inference deployment. Green blocks show Linker integrations; blue blocks show the LeRobot foundation; the hardware layer includes the Linker ETG high-precision electromagnetic tracking glove. Datasets carry images, state/action, statistics and the hardware contract. DAgger collection also records task outcomes and takeover frames for π0.5 RECAP training. Exported task models retain preprocessing configuration, statistics and that contract for validation and execution on the same station. Policy rollouts with human takeover feed back into DAgger collection. See the [developer guide](docs/development/README.md) for module boundaries and extension points.

## Key Features

- **DAgger collection in the browser:** switch between policy rollout and Pico human takeover in one session, recording intervention frames and task outcomes. [Collection workflow →](#π05-recap-and-dagger-collection)
- **Gesture primitives for collection without data gloves:** coordinate multiple fingers through named grasps, buttons and supported progress controls, while recording joint-level demonstrations.
- **Pico VR and gamepad teleoperation:** use spatial controller motion for single- or dual-arm collection, or a familiar gamepad for one arm and hand; recording, outcome labeling, initial-pose restore and policy rollout can be bound to Pico buttons.
- **Linker ETG high-precision electromagnetic tracking glove:** pose your hand in the glove to write keyframes of a custom gesture primitive in real time. [Overview →](#linker-etg-high-precision-electromagnetic-tracking-glove) · [Tutorial →](docs/tutorials/03-data-glove.md)
- **A web collection workbench:** configure devices, record episodes, review recordings, process data and export LeRobot datasets in one workflow.
- **Hardware-aware training:** carry joint definitions, hand configuration and state/action dimensions from collected data into training and checkpoints.

### Native π0.5 alignment

All figures below come from the **earlier LeRobot 0.4.2 environment**. The full GPU and JAX comparison has not been repeated on the current 0.6.1 baseline. These checks measure implementation agreement, not task success.

- **Operator and gradient alignment.** The native LeRobot PyTorch path aligns precision boundaries and arithmetic with OpenPI JAX. In each of FP32 and BF16, **95/95 forward checks** and **35/35 local-gradient checks** passed. [Implementation details →](docs/technical/pi05-alignment.md#实现改进)
- **Complete sampling precision.** Across 32 fixed cases with ten denoising steps, BF16 final actions were **bitwise identical in 32/32 cases**, covering **51,200 elements**. FP32 maximum absolute error was **8.8513 × 10⁻⁶**. [Results and tolerances →](docs/technical/pi05-alignment.md#固定参考的精度结果)
- **Dense training in native LeRobot.** A comparison of **430M trainable action-expert parameters** over **1,000 updates** produced a training-loss RMSE of **1.31 × 10⁻⁴** against OpenPI JAX. [Training protocol and curves →](docs/technical/pi05-alignment.md#动作专家的稠密训练)

[Configuration →](docs/technical/pi05-alignment.md#使用配置) · [Full alignment report →](docs/technical/pi05-alignment.md)

### π0.5 RECAP and DAgger collection

RECAP trains a value network from the success or failure of complete tasks, turns the advantage of each action into per-frame labels, and conditions π0.5 policy training on those labels. The policy rollouts and human takeovers it needs can be collected directly in the workbench:

1. Start the VLA model server first, then the hardware drivers and the matching station.
2. Open the workbench, select the correct station preset and tick **External policy control**; the session discovers ready model weights and preprocessing configuration. Click **Connect and start teleoperation** (连接并进入遥操作).
3. After starting a recording on the teleoperation and recording page, collect demonstrations with Pico, or click **Start rollout** (开启 rollout) to collect policy rollouts.
4. Hold Grip during a rollout to take over. Releasing Grip only stops motion and does not hand control back; the policy resumes after you click **Return control to policy** (交还策略控制) or press the button bound to `rollout_toggle`.
5. Save the take as success or failure. Complete-episode export maps the outcome to `episode_success` and records takeover frames in `linker.is_intervention`, so training knows both how the task ended and which actions came from human correction.

[RECAP principles and usage →](docs/tutorials/04-recap-dagger.md) · [Human takeover →](docs/tutorials/04-recap-dagger.md#13-录制页rollout-开关与人工接管) · [Implementation deep dive →](docs/technical/recap.md)

### Gesture primitives and teleoperation

Dexterous-hand collection is hard because multiple fingers must move together. Opening, pinching and enveloping grasps recur in every demonstration; driving each finger and joint by hand means coordinating the arm and many finger axes at once, which is slow to learn and hard to repeat. Gesture primitives package these coordinated motions into named actions: select one, confirm it, and focus on the arm's approach, grasp timing and placement.

- **Collect without data gloves.** Pico controllers, a gamepad, the keyboard or the workbench's hand panel can invoke primitives. No glove purchase, fitting or calibration is required, and there is no hand-to-robot retargeting setup, which lowers the barrier for teams without gloves.
- **One selection coordinates many fingers.** A single action carries the joint targets for multiple fingers, so the operator does not have to drive several inputs or trim each finger individually.
- **Reusable grasps.** Built-in gestures work out of the box. Edit hand poses joint by joint, arrange multiple keyframes and save them as a custom primitive that can be reused across demonstrations and tasks, reducing operator-to-operator variation.
- **Joint-level training data is preserved.** Collection records measured joint positions, joint targets and camera observations while the primitive runs, so the dataset keeps joint-level state/action and the policy learns continuous hand motion rather than an abstract gesture label.

| Input   | Arm                                                                                                                                   | Hand and gestures                                                                   | Best for                                            |
| ------- | ------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- | --------------------------------------------------- |
| Pico VR | Controller position and orientation drive the arm; Grip enables movement; left and right controllers can drive two arms independently | Buttons select and confirm gestures; the trigger adjusts supported gesture progress | Single- or dual-arm collection with spatial control |
| Gamepad | Sticks and the D-pad translate and rotate the end effector; adjustable speed modes                                                    | Buttons invoke gestures; triggers open/close or advance supported primitives        | One-side collection without a VR headset            |

Available gestures depend on the hand model; tasks can use built-in or custom gestures. The workbench's **Gesture primitives** panel supports search, execution, Home, stop and live speed adjustment. See the [interface carousel](#interface-carousel) for the seven workbench and gesture screens.

Common actions from the teleoperation and recording page are available as Pico controller button functions and can be rebound on the **Pico mapping** (Pico 映射) page: start recording, end recording as success, end recording as failure, discard the take, restore both arms' initial pose, toggle policy rollout, or run a specific gesture primitive. Operators can record, label outcomes and take over DAgger rollouts without returning to the browser. Grip (arm enable) and Trigger (gesture progress) are fixed; the built-in `policy_rollout` and `hybrid_collection` mappings provide default layouts for rollout collection.

Native Pico supports task presets for position or joint impedance control. [Mode selection →](docs/tutorials/02-web-data-collection.md#23-pico-位置控制与关节阻抗)

[Gesture workflow →](docs/tutorials/02-web-data-collection.md#8-手势原语) · [Pico setup →](docs/tutorials/02-web-data-collection.md#52-pico-映射-pico) · [Gamepad setup →](docs/tutorials/02-web-data-collection.md#51-手柄映射-gamepad)

### Linker ETG high-precision electromagnetic tracking glove

Gesture primitives already cover common grasps, and collection does not require a glove. When you need to record a new hand pose, the Linker ETG glove offers a more direct route: pose your own hand in the custom gesture primitive editor to create keyframes.

- **Read glove pose** (读取手套手姿)**:** read the current hand pose once and write it to the current keyframe. This edits the draft only and does not move the robot hand.
- **Glove follow** (手套跟随)**:** the glove continuously writes the current keyframe; with **Live follow** (实时跟随) also enabled, the O6 hand follows the glove.
- **Optional:** the glove is only used to enter gestures. Collection, slider editing and gesture execution work without it.

The glove outputs 21 hand keypoints, which are retargeted to the six active joint angles of the O6 hand. The O6 is currently the only supported hand.

| Fist                                                                                          | Yes                                                                                                 |
| --------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| ![The O6 hand follows the right Linker ETG glove into a fist](media/showcase/glove-fist.webp) | ![The O6 hand follows the right Linker ETG glove into a Yes gesture](media/showcase/glove-yes.webp) |

> **Availability:** the Linker ETG glove SDK is obtained from the vendor and is not distributed with this repository. SDK installation, hand calibration and editor usage are covered in the [data glove tutorial](docs/tutorials/03-data-glove.md).

### Web collection workbench

The workbench covers **Setup → Record → Review → Process → Export** in the browser:

1. **Setup:** select a station preset, check robot side, capture rate, camera mapping and the recording list, and tick the camera and ROS 2 topics to save; before connecting, confirm arm, hand and camera feedback in **Hardware health** (硬件健康).
2. **Record:** create a task and collection directory, and watch cameras, joint feedback, limit events and the gesture panel on one page; save episodes as success, pending review or failure.
3. **Review:** replay raw video and action curves, mark valid/void, task outcome and sub-task ranges; generate a LeRobot training set from valid successful demonstrations for the task, filtering invalid feedback, invalid actions and return-to-home frames.
4. **Process:** downsample, crop/resize, merge datasets or recompute statistics.
5. **Export:** pass the readiness check, then export HDF5 or LeRobot v2.1 layout, or push to Hugging Face Hub.

#### Interface carousel

![Workbench and gesture primitive interfaces: seven screenshots cycling every 6 seconds](media/showcase/workbench-gallery-en.gif)

[Try it with mock devices](#try-the-workbench) or follow the [collection guide](docs/tutorials/02-web-data-collection.md).

### Hardware-aware training and deployment

Training validates the hardware contract against the dataset and checkpoint. Deployment checks it again against the station. Use local or RPC inference for standard sampling and RPC for RTC. [Training](docs/tutorials/01-setup-and-deploy.md#9-模型训练) · [Deployment](docs/tutorials/01-setup-and-deploy.md#11-部署推理)

## Hardware demonstrations

These videos illustrate motions. They do not report trial counts, failures or success rates.

| Single-object pick-and-place                                                                          | Sequential two-object pick-and-place                                                                          |
| ----------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| [![Single-object pick-and-place preview](media/showcase/grasp-one.gif)](media/showcase/grasp-one.mp4) | [![Sequential two-object pick-and-place preview](media/showcase/grasp-two.gif)](media/showcase/grasp-two.mp4) |
| GIF at **2×** speed · [Full video, original speed](media/showcase/grasp-one.mp4)                      | GIF at **4×** speed · [Full video, original speed](media/showcase/grasp-two.mp4)                              |
| **Durian pick-and-place**                                                                             | **Dual-arm garment folding**                                                                                  |
| [![Durian pick-and-place preview](media/showcase/grasp-durian.gif)](media/showcase/grasp-durian.mp4)  | [![Dual-arm garment folding preview](media/showcase/fold-clothes.gif)](media/showcase/fold-clothes.mp4)       |
| GIF at **2×** speed · [Full video, original speed](media/showcase/grasp-durian.mp4)                   | GIF at **8×** speed · [Full video, original speed](media/showcase/fold-clothes.mp4)                           |

See [media details](media/showcase/README.md) for sources and encoding.

## Installation

The capture stack targets **Ubuntu 24.04 x86_64, ROS 2 Jazzy, Python 3.12, and Node.js 22**. Model training and inference use a separate Conda environment. See the [environment guide](docs/tutorials/01-setup-and-deploy.md) for system requirements, dependency locks, and device setup.

> **Source-only distribution.** This repository is installed from GitHub/source; it is not published to PyPI. It installs the `lerobot` and `linker_lerobot` import packages and `lerobot-*` commands. Do not install the upstream `lerobot` distribution in the same environment.

Clone the repository and install the host dependencies:

```bash
git clone https://github.com/Linkerbot-Evolabs/linker-lerobot.git
cd linker-lerobot
bash scripts/install_host_dependencies.sh
```

If Conda is not installed, bootstrap Miniforge and load its shell integration:

```bash
bash scripts/bootstrap_conda.sh --prefix "$HOME/miniforge3"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
```

Install the capture environment and build the workbench:

```bash
bash scripts/install.sh --profile core
source scripts/activate_linker.sh
linker-lerobot-check --strict --profile core --ros
npm --prefix web ci
npm --prefix web run build
```

New environments default to `core`. Select `--profile full` explicitly for gestures and hand messages from the pinned [primitive](https://github.com/linker-bot/primitive) dependency. Reinstallation uses the saved profile unless overridden.

## Try the workbench

Start a session with simulated devices:

```bash
bash scripts/run_mock_workbench.sh --port 8899 --data-root "$HOME/linker-lerobot/mock-data"
```

Open **http://127.0.0.1:8899** and select `mock_right_no_hand`. With the full profile, `mock_right_o6` also exercises the hand gesture workflow.

The workbench follows **Setup → Record → Review → Process → Export**.

## Hardware support

| Component          | Integration                                                          | Requirements                                                                                                              |
| ------------------ | -------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| Robot arms         | External 6- or 7-axis ROS 2 `JointTrajectory` drivers with Python IK | Joint feedback, units, limits, URDF, and TCP must match the physical robot.                                               |
| Native arm control | Seven-axis Pico Servo                                                | Install the vendor driver and SDK separately. The controller is included in the source checkout and sdist, not the wheel. |
| Dexterous hands    | Gesture mappings for O6, L6, L20/L25, G20, O20, and O30              | A compatible execution backend for each hand; the bundled CAN/C++ driver path is O6-specific.                             |
| Teleoperation      | Pico for single- or dual-arm operation; gamepad for one side         | Device mappings and coordinate frames configured for the station.                                                         |
| Cameras            | ROS camera topics and V4L2 USB capture                               | Matching drivers, image formats, frame rates, and calibration.                                                            |

The [hardware guide](docs/development/hardware.md) describes backend interfaces and extension points. The repository does not include vendor SDKs, datasets, task weights or site calibration. Train and deploy with the same hardware configuration.

**Known limits.** Keep capture and model environments separate. Obtain the glove SDK from the vendor. Real DECXIN cameras require site bindings and matching calibration when rectification is enabled. The package provides geometry and capture settings only. [Station setup](docs/tutorials/01-setup-and-deploy.md#5-创建站点)

## Documentation

See [docs/README.md](docs/README.md) for the full navigation. The step-by-step tutorials are currently in Chinese. The workbench UI is in Chinese; this README gives the Chinese label in parentheses after its English description.

| Step | Tutorial                                                                             |
| ---- | ------------------------------------------------------------------------------------ |
| 1    | [Environment setup and deployment](docs/tutorials/01-setup-and-deploy.md)            |
| 2    | [Data collection in the browser workbench](docs/tutorials/02-web-data-collection.md) |
| 3    | [Data glove (Linker ETG)](docs/tutorials/03-data-glove.md)                           |
| 4    | [RECAP training with DAgger](docs/tutorials/04-recap-dagger.md)                      |

Additional resources:

- [Troubleshooting guide](docs/troubleshooting.md)
- [Native π0.5 precision alignment](docs/technical/pi05-alignment.md): alignment results, implementation changes, configuration and memory use
- [SLA π0.5 policy](docs/technical/sla-pi05.md): spatial-language-action training, RTC, RECAP and deployment
- [RTC training](docs/technical/train-rtc.md): prefix-masked training, configuration fields and deployment delay
- [RECAP technical documentation](docs/technical/recap.md): model architecture, training and inference data flow, formulas, and CPU/GPU validation
- [Developer guide](docs/development/README.md): architecture, hardware adaptation, interface reference, upstream changes and release checks

## What's NEW!

- [2026/12] Simulation preview: teleoperation, data processing and model deployment in simulation are planned as a separate project.
- [2026/12] [SLA supervision](docs/technical/sla-pi05.md) for π0.5 supports caching frozen-teacher targets for offline student training.
- [2026/11] The **Linker ETG high-precision electromagnetic tracking glove** is now available. Wear the glove and pose your hand to record custom gesture primitives. The glove SDK is obtained from the vendor. [Overview →](#linker-etg-high-precision-electromagnetic-tracking-glove) · [Glove tutorial →](docs/tutorials/03-data-glove.md)
- [2026/11] **DAgger collection in the web workbench**: tick **External policy control** (外部策略控制) on the device setup page and the session discovers ready model weights and preprocessing configuration. The teleoperation and recording page records Pico demonstrations or policy rollouts; holding Grip during a rollout takes over control, and every frame records the intervention flag for RECAP training. [Collection workflow →](#π05-recap-and-dagger-collection)
- [2026/11] **Session actions on Pico buttons**: start recording, end recording as success or failure, discard the take, restore both arms' initial pose, and toggle policy rollout from the teleoperation and recording page can all be bound to Pico controller buttons, so a whole take can be completed without leaving the headset. [Pico setup →](docs/tutorials/02-web-data-collection.md#52-pico-映射-pico)
- [2026/11] Added **RECAP for π0.5**: value learning, advantage-conditioned training, policy rollout with human takeover, and complete-episode dataset export. [Principles and usage →](docs/tutorials/04-recap-dagger.md)
- [2026/12] Linker LeRobot v0.3.0 integrates the workbench, π0.5 training and deployment on LeRobot 0.6.1. [Changelog](CHANGELOG.md)
- [2026/11] Published the [π0.5 comparison with OpenPI JAX](docs/technical/pi05-alignment.md) from the earlier LeRobot 0.4.2 environment.
- [2026/10] LeRobot RTC training and deployment for π0.5: training leaves the prefix actions noise-free and randomizes the prefix length, then computes loss only on the remaining actions; deployment reuses the executed prefix and compensates delay. [Training →](docs/technical/train-rtc.md) · [Deployment →](docs/technical/train-rtc.md#4-部署时的-delay-选择)
- [2026/10] Hardware contracts travel from capture through training and export to deployment, validating joint definitions, hand configuration and state/action dimensions against the station. [Training →](docs/tutorials/01-setup-and-deploy.md#9-模型训练)
- [2026/09] The browser workbench covers **Setup → Record → Review → Process → Export**, with custom multi-keyframe gesture editing, episode review and HDF5 / LeRobot v2.1 / Hugging Face Hub export. [Guide →](docs/tutorials/02-web-data-collection.md)

## Repository structure

```text
src/linker_lerobot/      Hardware, recording, data processing, workbench, and deployment
src/lerobot/            LeRobot fork: models, datasets, training, and integrations
configs/                Hardware, teleoperation, station, policy, and task templates
scripts/                Installation, checks, and runtime entry points
web/                    Workbench frontend
examples/               Usage and integration examples
tests/                  Software and integration tests
third_party/            Pinned dependencies and native ROS components
provenance/             Source attribution and dependency notices
```

The `primitive` and optional `rokae_description_source` submodules provide upstream URDFs and meshes. Adapted runtime models are included in the Python package. See the [third-party source guide](third_party/README.md) for setup and regeneration.

Keep local station files, calibration, datasets, and model outputs outside the source tree. Configuration examples are templates; adapt device addresses and geometry to your installation.

## Contributing

Bug reports, documentation improvements, and hardware integrations are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) for code style, local checks, and pull request guidance. Follow the [Code of Conduct](CODE_OF_CONDUCT.md), and report security issues through the process in [SECURITY.md](SECURITY.md).

## Acknowledgements and license

Built on [Hugging Face LeRobot](https://github.com/huggingface/lerobot), whose code and original attribution are retained under [Apache-2.0](LICENSE). The [upstream README](provenance/upstream/README.md) and [fork change inventory](docs/development/upstream.md) document the project's foundation and integration changes.

Hand gestures use [LinkerBot Primitive](https://github.com/linker-bot/primitive), retaining its MIT/Apache-2.0 licenses and component notices. Other licenses and component attribution are listed in [provenance/](provenance/README.md).

Third-party components and their retained licenses are listed in [NOTICE](NOTICE) and [provenance/first-party.md](provenance/first-party.md).
