# Third-party sources

The following submodules are pinned to specific commits. Initialize them as needed
from the repository root:

```bash
# Hand gesture primitives and their O6 URDF/meshes.
bash scripts/setup_public_primitive.sh

# Manufacturer arm URDFs, for inspecting or regenerating the packaged models.
bash scripts/setup_robot_models.sh
```

Core installation and no-hand mock sessions use the packaged models without
initializing these submodules. New environments default to `core`; updating
an existing environment preserves its saved profile. Use `--profile full` for
gestures. On first checkout both gesture setup commands request a partial clone
and select the gesture package, messages, URDFs and documentation before
materializing files. Use the checksummed archive for offline installs or mirrors
that do not support partial clones. Existing source checkouts are left intact.

| Directory                   | Source                                                                                                        | Use                                                                                     |
| --------------------------- | ------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| `primitive/`                | [linker-bot/primitive](https://github.com/linker-bot/primitive), `5d0599eaf56e3f4cec9ff22dae57f4bddab40bd9`   | Hand gestures and `data/urdf` assets; MIT / Apache-2.0 with component notices           |
| `rokae_description_source/` | [RokaeRobot/rokae_ros2](https://github.com/RokaeRobot/rokae_ros2), `d6a508c38513d4c39b2f10f14275d0e26df7fb43` | URDF model sources; upstream also carries the vendor driver and SDK headers; Apache-2.0 |
| `linker_pico_servo/`        | This project                                                                                                  | Independent Pico servo controller, messages and mock system                             |

The Rokae setup script uses a sparse checkout containing the URDF directory and
upstream root notices. To inspect the original geometry as well, fetch meshes
explicitly:

```bash
git -C third_party/rokae_description_source sparse-checkout add rokae_description/meshes
```

The upstream repository at the pinned commit also contains the manufacturer
`rokae_hardware` driver and its SDK headers under `rokae_hardware/sdk/include`.
The documented setup script sparse-checks out only `rokae_description/urdf`, so
those directories are not fetched by that path. A plain
`git submodule update --init` or `git clone --recurse-submodules` checks out the
full upstream tree; a pre-existing full checkout is not automatically reduced by
the script. The prebuilt SDK libraries are not in that repository and must be
obtained separately from the manufacturer.

The Rokae arm driver is an optional external plugin supplied by the user from
the manufacturer or an internal release. This repository ships the independent
`linker_pico_servo` controller in Git and the source distribution (sdist).
Build it from those sources; it is not in the Python wheel. The original
`rokae_control_msgs` definitions are also included in the wheel. SDK setup is covered in the
[environment guide](../docs/tutorials/01-setup-and-deploy.md).

Adapted AR507 kinematics files are included in the Python package for offline use.
See their [source and regeneration instructions](../src/linker_lerobot/assets/ar507_SOURCE.md)
for the joint and frame mappings. Mock models are maintained in this repository.

When updating a submodule, review the upstream license and model/API changes, then
commit the gitlink with the integration changes. Keep upstream meshes and SDK
binaries out of this repository. Use a Git checkout to fetch submodules; GitHub
source archives omit their contents.
