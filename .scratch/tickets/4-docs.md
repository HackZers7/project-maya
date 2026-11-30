# Ticket 4: documentation

Blocked by: (none — can start in parallel with Ticket 1, but must MERGE
after 1-3 only if it references their final shapes; write against the spec,
merge last or in parallel with Ticket 1 since it documents the external
contract only).

Spec: /home/akuporosov/projects/maya-planning/SPEC.md
Notes: /home/akuporosov/projects/maya-planning/notes/repo-conventions.md

## Deliverable

1. docs/SETTINGS.md: document the `load-options` request field near the other
   request/env documentation (see how MAYA_VISION / HY4_PP are documented —
   notes quote the exact spots). Content (English): accepted endpoints,
   strict boolean values, the two keys, sticky semantics, synchronous reload
   + failure rollback, the two 400 conflict rules, silent HY4_PP proxy for
   non-hy4, unset-HY4_PP means serial (off) — do NOT claim the engine turns
   PP on by default. Example request JSON.
2. CHANGELOG.md: add an entry at the top in the repo's existing format
   describing the feature (read the file's top entry and match its style;
   English).

TDD is not applicable; verify by reading the rendered docs against the spec
wording and by checking the examples are valid JSON.

## Write limits

Modify docs/SETTINGS.md, CHANGELOG.md only.
