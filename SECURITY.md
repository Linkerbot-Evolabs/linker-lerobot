# Security reporting

Do not include credentials, robot addresses, private datasets or exploitable details in public issues.

Before public launch, maintainers must enable GitHub private vulnerability reporting and publish the responsible contacts. Use the repository Security tab to submit a private report once that channel is enabled. Do not assume this preparation repository already has a monitored reporting channel.

Include the affected commit, reproduction steps using a mock where possible, and impact. Never run untrusted contributions on a workstation connected to robot controllers. Public CI runs without production credentials or hardware access.

Before enabling external distribution, the owner must test receipt of a private report and record a named responder in MAINTAINERS.md. A contact copied from upstream does not establish monitoring for this fork. Publication tooling checks source and artifact evidence; repository visibility and reporting-channel access remain the owner's responsibility.
