# ADR-044 · Compose volume measurements and named image channels

Original proposal · 2026-12-22 · FEAT-0055 · Implementation merged · [PR #97](https://github.com/wx-ys/pynbody-extras/pull/97)

## Context

A grid can carry multiple fields in arbitrary axis order. Voronoi data has different geometry, while both sources can supply physical images for the existing image operations. Display RGB has already discarded information needed for photometry.

## Decision

Use the existing Post registry and Calculator signatures for volume transforms and image-producing operations. Preserve axis names, physical widths, units and missing samples. Use explicitly supplied physical periods for gas geometry. Store detached sites and scalar fields as a Measurement, rebuilding spatial indexes only when needed. Keep camera parameters portable. Leave rendering in plot and expose linear channels through ImageData. Reuse existing image operations per channel. Restrict the optional C++ extension to numeric arrays with reference paths and keep all unit and recipe handling in Python.

## Consequences

The portable `multiband_v1` record holds ordered name and image pairs.
Each image keeps its existing `image_v1` representation. Rebuilding the
mapping validates alignment and rejects duplicate names. Sorting the keys
would silently change the default RGB assignment.

Narrow the public type of FieldJob.volume from BoundPost[VolumeData] to its subtype VolumePlan to expose the new operations. Keep the original value.as_volume binding registered for replay with its original signature and hash. New chains have a dedicated plan identity, so caches may need refilling.

Grid smoothing assumes a regular grid and normalizes finite support while preserving missing cells. Gradients use physical cell centres. Saving a gas measurement costs space proportional to the selected sites and fields. Colour indices require compatible calibration. RGB display is terminal.
