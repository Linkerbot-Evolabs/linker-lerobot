# README media

These assets accompany the [project overview](../../README.md) and the [π0.5 alignment report](../../docs/technical/pi05-alignment.md).

## Architecture and workbench

- [architecture.svg](architecture.svg) is the Chinese-language editable layered diagram of the hardware and device-driver access path, the ROS 2 communication boundary, the collection workbench (demonstration capture, DAgger collection and RECAP dataset export), model training (native π0.5 alignment, LeRobot RTC and π0.5 RECAP), and inference deployment with LeRobot RTC. A second return loop carries policy rollouts with human takeover back to DAgger collection. Green denotes Linker integrations; blue denotes the LeRobot foundation; gray denotes hardware and drivers. The hardware layer includes the Linker ETG data glove.
- [architecture-en.svg](architecture-en.svg) is the English-language version of the same diagram, used by the English README.
- [workbench-setup.webp](workbench-setup.webp) is a direct Chromium capture of the device setup page, served by this repository's web backend. The built-in `mock_right_no_hand` configuration is selected, but no session has been started. The page contains no injected camera frames or simulated API responses. The capture is cropped and scaled to 1600 × 889 for the README gallery.

### Collection workflow screenshots

[workbench-record.webp](workbench-record.webp), [workbench-custom-gesture.webp](workbench-custom-gesture.webp), [workbench-review.webp](workbench-review.webp), [workbench-dataset.webp](workbench-dataset.webp), [workbench-gamepad-mapping.webp](workbench-gamepad-mapping.webp) and [workbench-pico-mapping.webp](workbench-pico-mapping.webp) are Chromium captures from a working Pico station. They show the teleoperation and recording page, the custom multi-keyframe gesture editor, episode review, task-level dataset generation, and gamepad and Pico mapping.

The record, review, dataset and Pico mapping captures have local data-directory paths or internal preset names pixelated. No other content was changed beyond cropping or resizing to 1600 px wide and WebP encoding.

The README embeds two seven-frame carousel previews: [workbench-gallery.gif](workbench-gallery.gif) with Chinese captions and [workbench-gallery-en.gif](workbench-gallery-en.gif) with English captions. Both are 1280 × 711, hold each frame for 6 seconds and loop. They are generated from the seven WebP captures above.

[workbench-gallery.html](workbench-gallery.html) is a self-contained carousel page for local use: the seven WebP captures are embedded as data URIs, so the single file opens directly in a browser without a server. It provides slow auto-play, click-to-zoom lightbox preview, previous/next controls and a play/pause toggle. GitHub Markdown does not execute button scripts, so the README embeds the GIF previews instead.

## Demonstration clips

The project supplied `grasp_one.mp4`, `grasp_two.mp4`, `抓取榴莲.mp4` and `叠衣服demo.mp4`. The previews cover the full clips at reduced resolution and accelerated playback; the MP4 versions retain all source frames at original speed. MP4s use H.264, have no audio track and place playback metadata at the start of the file.

| Asset                                | Source           | Dimensions | Playback                      | Size     |
| ------------------------------------ | ---------------- | ---------- | ----------------------------- | -------- |
| [grasp-one.gif](grasp-one.gif)       | `grasp_one.mp4`  | 480 × 272  | 2×, approximately 8 fps       | 2.13 MiB |
| [grasp-two.gif](grasp-two.gif)       | `grasp_two.mp4`  | 480 × 272  | 4×, approximately 8 fps       | 2.45 MiB |
| [grasp-durian.gif](grasp-durian.gif) | `抓取榴莲.mp4`   | 480 × 272  | 2×, approximately 8 fps       | 3.60 MiB |
| [grasp-one.mp4](grasp-one.mp4)       | `grasp_one.mp4`  | 960 × 544  | Original speed, 16.83 seconds | 1.21 MiB |
| [grasp-two.mp4](grasp-two.mp4)       | `grasp_two.mp4`  | 960 × 544  | Original speed, 30.46 seconds | 2.47 MiB |
| [grasp-durian.mp4](grasp-durian.mp4) | `抓取榴莲.mp4`   | 960 × 544  | Original speed, 18.41 seconds | 1.85 MiB |
| [fold-clothes.gif](fold-clothes.gif) | `叠衣服demo.mp4` | 480 × 272  | 8×, approximately 8 fps       | 3.81 MiB |
| [fold-clothes.mp4](fold-clothes.mp4) | `叠衣服demo.mp4` | 960 × 544  | Original speed, 66.77 seconds | 2.79 MiB |

The captions describe visible actions. The clips are not a measurement of π0.5 numerical accuracy or task success rate.

## Data glove clip

[glove-gesture-editor.mp4](glove-gesture-editor.mp4) and [glove-gesture-editor.gif](glove-gesture-editor.gif) accompany the [data glove tutorial](../../docs/tutorials/03-data-glove.md). The source is the project's 2026-11-11 screen recording `录屏 2026-11-11 13-48-16.webm` (1787 × 997, VP8, 125.16 seconds), captured on a working left-arm Pico station while a Linker ETG glove drove an O6 hand through the custom gesture editor.

| Asset                                                | Dimensions | Playback                       | Size     |
| ---------------------------------------------------- | ---------- | ------------------------------ | -------- |
| [glove-gesture-editor.gif](glove-gesture-editor.gif) | 720 × 402  | 6×, 6 fps                      | 1.09 MiB |
| [glove-gesture-editor.mp4](glove-gesture-editor.mp4) | 1280 × 714 | Original speed, 125.17 seconds | 1.55 MiB |

The MP4 is H.264 at 30 fps with no audio track and playback metadata at the start of the file. No content was changed beyond scaling and re-encoding.

[glove-fist.webp](glove-fist.webp) (1279 × 998) and [glove-yes.webp](glove-yes.webp) (1280 × 960) are the project's 2026-11-23 photos `fist.jpg` and `yes.jpg`: an O6 hand following a right-hand Linker ETG glove into a fist and a Yes gesture. They appear in the README glove section and the data glove tutorial. They were re-encoded to WebP at quality 85 with metadata removed; the image content is unchanged.

These small demo files are stored directly in Git. The showcase GIFs and MP4s have a 4 MiB per-file pre-commit limit; other files retain the repository's standard size checks and LFS rules.

## Alignment figure

[pi05-training-curves.png](pi05-training-curves.png) is the original 1870 × 1190 figure supplied with the project's native π0.5 alignment report. It retains the experiment's labels, including “LeRobot native v5”; that label identifies the experiment implementation, not this repository's release version. The figure shows all 1,000 unsmoothed training-loss and gradient-norm measurements and their differences from OpenPI JAX.

The [alignment report](../../docs/technical/pi05-alignment.md) (in Chinese) describes the protocol, numerical results and limits of the comparison.
