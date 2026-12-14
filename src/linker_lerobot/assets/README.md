# Robot models

| Resource                                      | Purpose                                                                |
| --------------------------------------------- | ---------------------------------------------------------------------- |
| `arm7.urdf`, `mock_arm6.urdf`                 | Minimal models authored for mock sessions and tests                    |
| `ar507_right_tcp.urdf`, `ar507_left_tcp.urdf` | Manufacturer-derived, base-local AR507 kinematics with SDK joint names |
| `ar507_dual_driver.urdf`                      | Both AR507 chains with nominal world-to-base mounts for the driver     |
| `ar507_dual_mounts.urdf`                      | Explicit mount inputs used to reproduce the dual assembly              |

The AR507 models omit visual and collision geometry. Their TCP is the manufacturer's link7
+97 mm Z frame. Configure hand frames and workcell calibration separately. Source
revisions, licenses and generation commands are in [ar507_SOURCE.md](ar507_SOURCE.md).

Upstream arm and hand models are in the `rokae_description_source` and `primitive`
submodules. See the [third-party source guide](../../../third_party/README.md).
