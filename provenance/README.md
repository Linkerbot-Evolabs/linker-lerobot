# Source and dependency attribution

This directory records public source notices and dependency attribution:

- [components.json](components.json): machine-readable component scopes, retained
  evidence and authorization status. An `owner_authorized` entry names its
  reviewer and references the evidence used by the project.
- [first-party.md](first-party.md): first-party Linker implementations and the
  third-party components retained beside them.
- [primitive/](primitive/): the pinned public LinkerBot Primitive license and
  attribution.
- [evo-rl/README.md](evo-rl/README.md) and
  [hxdoit-lerobot/README.md](hxdoit-lerobot/README.md): Apache-2.0 sources
  adapted for RECAP and for the TD3+BC policy and learner changes.
- [frontend-dependencies.json](frontend-dependencies.json): frontend dependency
  license inventory.
- [Third-party sources](../third_party/README.md): pinned public submodules,
  optional fetch commands and local adaptations.
- [upstream/README.md](upstream/README.md) and
  [upstream/CONTRIBUTING.md](upstream/CONTRIBUTING.md): preserved upstream
  project and contribution descriptions; historical attribution, not this
  project's setup instructions.

Component-specific LICENSE, NOTICE and SOURCES files remain beside their source.
This directory records provenance; it does not grant rights beyond the
applicable licenses.
