# Publication maintenance review — 2026-10-22

This is an engineering record, not a legal opinion or certification.

## Changes

- Removed current offers of commercial licenses, paid pilots, hosting,
  consulting, and paid support from the current publication surface.
- Preserved existing AGPL rights and compatibility for legacy license tokens.
- Labeled institutional queue data as fictional, replaced realistic personal
  names and identifiers, and retained numerical scenario inputs.
- Identified the 15-task gatekeeper corpus as handwritten toy code, distinct
  from official SWE-bench or upstream pull requests. Cost figures are modeled.
- Documented the separate historical aggregate novelty-score reference;
  its source abstracts and individual identifiers are not bundled there.
- Added declarations and shipped license/notice texts for the 36 third-party
  Rust packages in Cargo.lock. This is a dependency inventory, not a guarantee
  of compliance for every distribution format.

## History scope

Checked 63 commits reachable from locally available origin refs
and the 15 tags for the historical `data/raw` and `data/normalized`
paths: neither path was present. The public main history begins with the
sanitized snapshot `9d7bd5c`. The synthetic OpenReview fixture's only main-branch
history entry is that snapshot.

The aggregate novelty reference retains its existing corpus description;
its original retrieval permissions were not independently verified.

This targeted check does not prove that every historical file is free of
third-party material or personal data. Tags and release assets were preserved;
external archives and previously published registry packages were not changed.
Current scope and publication status are described in DATASETS.md and LICENSING.md.

## Matters that require the maintainer's facts

Code provenance, employer/client agreements, and collaborator permissions
cannot be verified from a license file. The maintainer must establish the
right to publish and license the contributions. A change in website wording
does not determine German business, tax, or provider-identification obligations.
If commercial activity resumes, assess registration, operator disclosures,
privacy practices, contracts, and deployment-specific requirements first.

Optional Python packages, container images, third-party tools, external data,
and old downloadable packages require their own distribution checks. License
and warranty notices do not establish production safety.
