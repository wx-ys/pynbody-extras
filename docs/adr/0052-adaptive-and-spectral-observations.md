# ADR-052 · Adaptive traversal, reconstructed statistics and optically thin emission

Original proposal · FEAT-0063 · Implementation merged · [PR #104](https://github.com/wx-ys/pynbody-extras/pull/104)

Supersedes the restrictions on reconstructed statistics in ADR-051 for supported linear reconstructions.

The optional C++ extension accepts numerical geometry and ray endpoints. Python retains physical units, validation and the reference traversal. The same packed, ordered segments serve both the scalar reductions and gas rendering. Storage and calculator identity stay independent of native availability.

Split reconstructed profiles at limiter transitions and weight zeroes. Two-point Gauss integration on each linear piece is exact for the cubic weighted second moment. Center the samples before accumulating dispersion. Include the one-sided cell limits in extrema. Resolve ties in camera traversal order. Record the midpoint of the first maximal plateau, including constant chords, or the extreme endpoint for an isolated maximum.

The properties layer reads explicit APEC tables and integrates band coefficients, retaining source-frame emissivity and the historical custom spectra contract. The visualization adapter projects energy and photon emissivity in physical length and applies 1/(4π) and the appropriate redshift factors. Explicitly excluded sites keep their Voronoi cells with zero emission. Keep instrument assumptions out of the gas model. Ideal expected counts use an explicit angular diameter distance, exposure and constant effective area. No implicit downloads, assumed distance, foreground absorption, point sources or detector response matrices.
