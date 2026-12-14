# Maintenance and release responsibilities

Project ownership: the `linker-bot` organization. Before public launch the owner must assign named code reviewers and security responders, enable protected `main`, and require the public CI checks.

Changes to joint mappings, controller behavior or checkpoint contracts require focused regression evidence. Field validation belongs to a named operator and device profile; mock tests never imply field validation.

Source releases use `vMAJOR.MINOR.PATCH` tags. Project version, upstream LeRobot baseline and dataset format versions are independent. Public changes are reviewed and backported to the internal integration branch; private branches are never mirrored automatically.

## Assignment record

The organization owner must record actual people and monitored channels before launch. No assignment is implied by the roles below.

| Responsibility          | Required evidence                                                               | Current state                                                                                                                 |
| ----------------------- | ------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| Code review and release | Named reviewers, protected main and required CI                                 | Owner assignment pending                                                                                                      |
| Source authorization    | Component evidence covering first-party implementations and third-party notices | First-party implementations recorded; vendor SDK/driver is optional and not shipped; see NOTICE and provenance/first-party.md |
| Security response       | Named responder and tested private reporting channel                            | Owner assignment pending                                                                                                      |
| Community moderation    | Monitored contact in CODE_OF_CONDUCT.md                                         | Owner assignment pending                                                                                                      |
| Physical validation     | Named operator, device profile and validation result                            | Per-device validation required                                                                                                |

Use the [release guide](docs/development/releasing.md) to review component provenance, source identity and artifact hashes. A passing build cannot replace these assignments or authorization evidence. No automatic public package or source release is introduced by the validation workflow.
