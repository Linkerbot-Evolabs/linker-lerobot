# First-party implementations and retained third-party notices

## Linker LeRobot v0.3.0 release

The recording, MCAP conversion, Pico bridge, hand hardware plugin, and camera
integration in this repository are Linker implementations. They were developed
for Linker hardware; the company's internal framework was used only as a
behavioral reference. No internal framework source is copied into this tree, and
no internal framework package is imported or linked at runtime.
`scripts/check_standalone.py` enforces that runtime boundary.

The project owner provided this provenance statement. Detailed development
records remain in the private release record; this file records the public
attribution position.

## MuJoCo Pico operator extension

The simulation client and workbench use the `teleop_remote.v1` schema, generated
Python binding and envelope helpers in `src/linker_lerobot/pico/teleop_remote/`.
Session and neutral-input checks follow `SimService` commit `4bb8639a`.
The device bridge continues to use the PXREAService protocol listed below.

## Retained third-party components

| Path                                       | Component                                            | License                          | Evidence                               |
| ------------------------------------------ | ---------------------------------------------------- | -------------------------------- | -------------------------------------- |
| `src/linker_lerobot/cameras/decxin_driver` | `usb_cam` capture code (Bosch / Evan Flynn)          | BSD                              | `LICENSE`, `SOURCES.md`                |
| `src/linker_lerobot/cameras/native_jpeg`   | Bernd Pfrommer image-transport publisher             | Apache-2.0                       | `LICENSE`, `SOURCES.md`                |
| `src/linker_lerobot/pico/pico_teleop_pkg`  | PXREAService protocol from XRoboToolkit-PC-Service   | Apache-2.0                       | `PROTOCOL_NOTICE.md`                   |
| `src/linker_lerobot/ros2/hand_driver/hop`  | LinkerHand O30 HOP C++ port (HOP v0.0.3 reference)   | Apache-2.0                       | `hop/ORIGIN.md`, `LICENSE`, `NOTICE`   |
| `third_party/linker_pico_servo`            | Linker Pico servo controller                         | Apache-2.0                       | `package.xml`                          |
| `third_party/primitive`                    | LinkerBot Primitive                                  | MIT / Apache-2.0                 | `provenance/primitive/`                |
| `third_party/rokae_description_source`     | Rokae manufacturer URDF sources                      | Apache-2.0                       | `.gitmodules`, `third_party/README.md` |
| `src/linker_lerobot/assets/ar507_*`        | AR507 kinematics derived from the public Rokae model | Apache-2.0                       | `ar507_SOURCE.md`, `ar507_LICENSE.txt` |
| `src/lerobot`                              | Hugging Face LeRobot                                 | Apache-2.0 with retained notices | `provenance/upstream/`, root `LICENSE` |
| `provenance/evo-rl`                        | MINT-SJTU/Evo-RL                                     | Apache-2.0                       | `provenance/evo-rl/`                   |
| `provenance/spatial-forcing`               | OpenHelix-Team/Spatial-Forcing                       | MIT / Apache-2.0                 | `provenance/spatial-forcing/`          |
| `provenance/hxdoit-lerobot`                | hxdoit/lerobot                                       | Apache-2.0                       | `provenance/hxdoit-lerobot/`           |
| `web`                                      | Frontend packages                                    | Per-package inventory            | `web/public/THIRD_PARTY_NOTICES.txt`   |

Model checkpoints and tokenizers are not bundled. Users obtain them under the
terms published by their upstream providers (for example Gemma/PaliGemma,
NVIDIA GR00T/Cosmos, MolmoAct2, WALL-OSS, InternVL3, SLA_base). The project's
Apache-2.0 license covers this repository's source, not those external assets.
