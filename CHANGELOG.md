# Changelog

## 0.3.0 — first public source release

- Publish the first-party implementations with a root NOTICE, a first-party provenance statement and the public LinkerBot Primitive license.
- Remove the vendor Rokae driver from the public tree; keep the original `rokae_control_msgs` and make `linker_pico_servo` independent with local messages and an in-package impedance profile.
- Attribute the PXREAService protocol to XRoboToolkit-PC-Service (Apache-2.0) and remove a legacy third-party maintainer/path.
- Replace the private gesture fixture and legacy patch series with the public `linker-bot/primitive` release.
- Add **Linker ETG high-precision electromagnetic tracking glove** support for recording custom gesture primitives. The proprietary vendor SDK is external and is not distributed with this repository.
- Harden the local workbench: contain the SPA fallback, reject cross-site state changes, validate WebSocket Origin, default Pico to loopback, and restrict dataset roots/outputs to the configured data root.
- Sanitize camera serials, dataset handles, test addresses and publication metadata; document external model-weight licenses.

- Base the framework on LeRobot 0.6.1 while retaining Linker collection, hardware contracts, native π0.5 alignment and SAC/VINE algorithms. Adopt the split dataset writer and new training/model interfaces, retain compatibility imports and refresh the capture/model dependency locks. Full GPU alignment and hardware validation remain pending.
- Let saved, non-locked web presets connect with their saved Pico mapping: station-baseline mapping differences are warnings, while unsaved edits, locked fixed templates and pose-library regressions remain blocking.
- Add `lerobot-value-eval` to compare raw value predictions with reconstructed training targets on held-out episodes, with optional train/test metrics, terminal-error deltas, and PNG/JSON reports.
