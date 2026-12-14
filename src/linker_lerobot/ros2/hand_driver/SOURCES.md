# Hand hardware plugin provenance

This is a Linker ROS 2 hardware plugin for the O6 hand. The HOP layer under
`hop/` is a translated and modified C++ port, maintained by LinkerHand
manufacturing, of the HOP v0.0.3 reference in the public
[LinkerHand O30 ROS 2 SDK](https://github.com/linker-bot/linkerhand-o30-ros2).
The implementation reference is `v1.0.0` (`39cc2c8...`); the Apache-2.0
license basis is the repository LICENSE at `v3.0.2`/main (`d7276ab...`).
The HOP layer is retained as protocol reference but `on_init` currently
validates O6 left/right only. See `hop/ORIGIN.md`, `LICENSE` and `NOTICE`.
The vendor `libcanbus` transport library is proprietary, is not bundled in
this source repository, and is not covered by the Apache-2.0 grant; the vendor
wrapper installs it from a user-supplied SDK snapshot.

The package/plugin names, bounded SocketCAN reads, startup/freshness checks and
shutdown behavior are Linker changes. No internal framework source is copied and
no internal framework package is imported or linked at runtime.
