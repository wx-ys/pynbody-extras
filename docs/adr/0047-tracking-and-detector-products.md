# ADR-047 · Tracking and detector products

Original proposal · FEAT-0058 · Implementation merged · [PR #100](https://github.com/wx-ys/pynbody-extras/pull/100)

Keep the physical time scheduler and existing CameraPath storage. Interpolate physical camera poses into ordinary cameras. Source adapters in viz join explicit object identities, physical times and positions before constructing a path. Expose missing intervals. Never use a display blend as a galaxy measurement.

New projections own their ray directions, solid angles and pixel validity. Preserve historical orthographic and perspective settings. Mask invalid pixels before returning scientific or display products. Tiling subdivides detector coordinates, leaving gas sites and their acceleration index intact. Project stars globally before assigning them to detector tiles. Use a single HDF5 writer with a completion bitmap. Validate source, camera, observation settings and layout before resuming.

Diagnostics consume the same physical geometry, ray tracing and reconstructed fields. Pixel outlines are discrete boundaries. Inverse distance weighting is a point-sampling diagnostic, with no claim of mass conservation. Keep these alternative samples separate from production projection and render kernels. Use checked optional C++ numerical kernels and retain a Python path.
