# ADR-026 · Particle overlap and SubLink trees

2026-12-12 · User requested SubLink input. Implementation merged in [PR #61](https://github.com/wx-ys/pynbody-extras/pull/61).

1. Compare exact selections inside the same database and typed snapshot revision.
   Count distinct root indices and report sequence equality separately. Missing
   membership is unknown. A host relation is independent of particle inclusion.
   The runtime owns the calculation on SavedInput facts. The database resolves
   those facts through the same object handle as Study and calculator execution.
2. Use the [SubLink specification](https://www.tng-project.org/data/docs/specifications/#sec4a).
   A node has one later descendant or none, and zero or more earlier direct
   progenitors. Preserve FirstProgenitorID, including through skipped snapshots.
   SubhaloID is a tree pointer. (SnapNum, SubfindID) is the catalogue coordinate.
   A cropped tree can have external pointers. Report them at the traversal
   boundary. Never replace the main progenitor with a particle-overlap match.
3. The core owns HDF5 projection and traversal. The Database layer stores source,
   name, revision, topology and explicit per-snapshot catalogue bindings in one
   transaction. No changes to existing input identities, host links or caches.
   Binding an entire catalogue revision supports partial samples without creating
   fake particle selections. Missing catalogue objects remain unavailable.
   Writable open creates the three additional tables. A read-only open of an
   older database leaves it unchanged. A missing tree revision raises KeyError.
   The primary key for each node is (version_id, subhalo_id). Its secondary
   unique key is (version_id, snap_num, subfind_id). TreeVersion scopes the
   unique name and revision to the project. TreeCatalogue pins a catalogue
   revision for each bound snapshot. TreeVersion stores only the selected
   root SubhaloID, if any. Its catalogue key is derived from the node.
4. These decisions draw on [pynbody bridges](https://pynbody.readthedocs.io/latest/tutorials/bridge.html)
   and [tangos directed links](https://tangos.readthedocs.io/en/latest/reference/data_model.html).
   Neither runtime matching nor a new external graph dependency is required.

### Study export on Windows (BUG-0017)

The existing no-overwrite contract in ADR-021 applies on all three platforms.
Close the staged file before publishing or cleaning it up. Use Windows rename
or POSIX link for a new file, and replace only with explicit overwrite consent.
