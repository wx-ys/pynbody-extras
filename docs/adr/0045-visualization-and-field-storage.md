# ADR-045 · Visualization and field storage

Original proposal · FEAT-0056 · Implementation merged · [PR #98](https://github.com/wx-ys/pynbody-extras/pull/98)

## Decision

Declare pynbodyext.viz as a high-level public package above the existing layers. Keep the existing lazy root exports. Only explicit use of persistence may require SQLAlchemy. The facade coordinates particle, array, measurement, calculator and result inputs. Plotting stays independent of the calculator graph, the database and the facade. Bind existing ImagePlan and VolumePlan nodes and add registered observation operations in calculate.bins. Keep unit-bearing geometry explicit when detaching arrays. Borrow inputs only for the duration of native calls.

Use portable records for the observation, image bands, camera and transfer descriptions. Keep camera parameters compact and include settings in the calculator signature. Scientific maps retain their own units and valid paths. Visual display settings cannot truncate physical integrals. The observation composes existing kernels, so multiple outputs may traverse a sightline repeatedly.

Extend the existing metadata summaries for discovery. Keep inline results as the default. External HDF5 files require explicit opt-in and unique immutable paths. Separate file access from ordinary descriptor decoding and keep metadata browsing independent of particle and file loads. Reuse the existing storage and solver contracts.

Only the store boundary calls `ValueCodec.encode_result`. Signatures and content hashes still use the inline codec. With `viz.HDF5Storage`, eligible root and dictionary products are written once per output, including Pipeline leaves. Keep the descriptor and pinned receipt in SQL. Restore the geometry of cropped grids from the existing field product format. Resolve a discovery hit through its owning database and pinned summary before reading one external product.

The caller owns a trusted absolute directory. A SHA-256 scan is the default even for partial reads. A trusted immutable directory can opt out of this scan. File creation precedes the database commit, so failed saves can leave unreferenced files. No implicit garbage collection is safe in the presence of historical receipts, backups and other stores. Keep storage policy independent of the scientific recipe. Reusing a cached result retains its existing storage.
