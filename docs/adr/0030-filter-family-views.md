# ADR-030 · Family fields in filtered measurements

2026-12-13 · Accepted by the maintainer · BUG-0019

A boolean mask records membership but cannot tell pynbody which family's
stored fields to read. For gas, an ordinary indexed view can derive a
different density even when the file supplies one.

- Keep the public mask and existing evaluation order. Carry the resolved family
  with the raw result of a FamilyFilter. Intersections retain an unambiguous
  family constraint. Unions, negations and arbitrary masks imply no family.
- Apply the exact selection to its current parent and expose that family
  through pynbody's native interface. Do this lazily when a consumer requests
  the view. Preserve duplicates, order, selection observations and units.
  Sibling predicates still evaluate on their original input.
- The maintainer also chose to fail on a field name collision. Check the
  requested array at read time on the native family view, including reads
  through its subviews. If the root holds both a global array and a stored
  array for this family under that name, raise ValueError before returning
  a value. This prevents storing the ambiguous result. Unrelated fields
  remain usable. Never delete, reload or replace the caller's root arrays.
  A copy-on-access snapshot can copy only the shadowing value. Also
  check each backing root using array names alone, without forcing a load.
- Bump FamilyFilter to signature version 1. Existing recipes that contain
  it get a different hash. A v0 result remains readable by pinned receipt.
  No rewrite of historical payloads, aliases or Study definitions.
