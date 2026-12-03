# Public release checklist (AIOS Core)

This repository is currently private. **Do not change its visibility until the checks below are completed.**

## Security and privacy
- [ ] Scan every tracked file and **full Git history** for API tokens, passwords, private keys, internal addresses, personal information, and customer material (for example with Gitleaks).
- [ ] Rotate and revoke any exposed credentials. Removing secrets from HEAD alone is not sufficient.
- [ ] Review Docker, infrastructure, deployment scripts, tests, sample data, docs, and commit history for sensitive metadata.
- [ ] Verify that GitHub Actions logs, issues, pull requests, and release artifacts contain no confidential data.
- [ ] Review third-party license obligations and confirm ownership/right to publish each component.
- [ ] Have a second reviewer approve the public release.

## Open-source readiness
- [ ] Choose and add an explicit license (e.g. MIT or Apache-2.0) after owner approval.
- [ ] Update README with implemented vs. planned features, local prerequisites, quick start, and security notes.
- [ ] Add CONTRIBUTING.md, SECURITY.md, and a code of conduct as appropriate.
- [ ] Run tests, lint, dependency vulnerability scanning, and secret scanning.
- [ ] Verify that example configuration values are placeholders.

## Publication
- [ ] Prefer a **new, sanitized public repository with a clean history** if the private history cannot be confidently cleared.
- [ ] Obtain explicit owner approval for the final public repository content and license.
- [ ] Publish, then validate accessibility without being signed in.
- [ ] Document first public release and keep developing publicly.

**Note:** Making a repo public does not automatically qualify it for Anthropic's Claude for Open Source program; contribution history and ecosystem impact must be genuine and independently verifiable.
