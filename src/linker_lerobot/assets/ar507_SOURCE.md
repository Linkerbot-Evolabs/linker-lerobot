# AR5_07 TCP kinematics and dual driver assembly

Derived from [RokaeRobot/rokae_ros2](https://github.com/RokaeRobot/rokae_ros2/tree/d6a508c38513d4c39b2f10f14275d0e26df7fb43),
commit `d6a508c38513d4c39b2f10f14275d0e26df7fb43`,
`rokae_description/urdf/AR5-5_07R-W4C4A2.urdf.xacro`.
Apache-2.0; see [ar507_LICENSE.txt](ar507_LICENSE.txt).
The original manufacturer files are pinned in `third_party/rokae_description_source`.
This directory contains the generated runtime models.
The original right-arm import was recorded at project commit
`94168d563d1835aa7b964b5a5ad3f00e1e1d117d`.
The conversion preserves SDK joint ordering, axes, origins, limits and inertias,
and renames `joint1..7` to `r_joint_1..7`. It removes the world mount and
visual/collision elements to produce a base-local FK/IK model. `r_tcp` is the
manufacturer link7 +97 mm Z frame, not the O6 palm or fingertips.

## Left arm and dual assembly

`ar507_left_tcp.urdf` is independently imported from the same upstream commit's
`AR5-5_07L-W4C4A2.urdf.xacro`; it is not inferred by mirroring the right arm.
It uses `l_joint_1..7`, `l_base_link` and `l_tcp`, with the same conversion applied
to the left-arm source. Both source chains have equal kinematic parameters; each
is checked against its own model.

`ar507_dual_driver.urdf` combines those two chains. The two world-to-base
mount joints originally came from a local `dual_arm_ar507_body.urdf` assembly: left
translation `[0,0,0]`, roll `-pi/2`; right translation `[0,-0.18,0]`, roll `pi/2`.
These nominal mounts are stored in [ar507_dual_mounts.urdf](ar507_dual_mounts.urdf)
for reproduction. Measured workcell calibration is supplied separately.
The joint driver uses this dual assembly, while per-arm IK uses the base-local
models. Hand frames are configured separately.

## Reproduce the packaged models

Run the following from the repository root. The converter uses Python's standard
library and writes to a temporary directory for comparison:

```bash
bash scripts/setup_robot_models.sh
MODEL_SOURCE=third_party/rokae_description_source/rokae_description/urdf
MODEL_OUTPUT=$(mktemp -d)
python scripts/import_ar507_tcp_model.py "$MODEL_SOURCE/AR5-5_07L-W4C4A2.urdf.xacro" \
  --side left --output "$MODEL_OUTPUT/ar507_left_tcp.urdf"
python scripts/import_ar507_tcp_model.py "$MODEL_SOURCE/AR5-5_07R-W4C4A2.urdf.xacro" \
  --side right --output "$MODEL_OUTPUT/ar507_right_tcp.urdf"
python scripts/import_ar507_tcp_model.py "$MODEL_SOURCE/AR5-5_07R-W4C4A2.urdf.xacro" \
  --side both --left-source "$MODEL_SOURCE/AR5-5_07L-W4C4A2.urdf.xacro" \
  --mounts-source src/linker_lerobot/assets/ar507_dual_mounts.urdf \
  --output "$MODEL_OUTPUT/ar507_dual_driver.urdf"
for model in ar507_left_tcp ar507_right_tcp ar507_dual_driver; do
  cmp "$MODEL_OUTPUT/$model.urdf" "src/linker_lerobot/assets/$model.urdf"
done
```

Input SHA-256 digests:

- `AR5-5_07L-W4C4A2.urdf.xacro`: `06e634d76343018a156b694d3ff14feb5fe0295d6fdccbf1674b9d346d3e08ad`
- `AR5-5_07R-W4C4A2.urdf.xacro`: `d6abb972226fa133c52d93e10a4f3ad0e1c383df647e8348d764947f43c4fe70`
- `ar507_dual_mounts.urdf`: `0761d53b7cc18219c0765cbb4bedc8fa45bc1ab2d0652fcdb8fc1ee85795de81`

The historical full site assembly, imported October 12, 2026, had SHA-256
`813bb56948413a8e9e39b6d9d52276940d98fb7457f81f685205efecd03cd359`.
It is not distributed; only its two nominal mount joints are used here.
