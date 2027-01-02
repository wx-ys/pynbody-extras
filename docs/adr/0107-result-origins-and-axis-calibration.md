# ADR-107 · Result origins and calibrated axes

2027-01-02 · BUG-0042 · Decision for review

## Re-saving a measurement

The recorded execution input, original version and latest receipt have different roles. Reconstruct the execution input from the stored provenance independently of the editable public fields. Before encoding or registering anything, compare that input to the supplied provenance and require a stored result to have a source pin and a pinned receipt at that source address. Use the typed cache address, including the full recipe hash. Later successful saves can issue a different version at that address. Retain the first pin as the source of membership evidence.

A fresh session input can still receive an explicit stable alias. Replacing the receipt on a loaded result cannot grant another alias. Historical reads remain available. These checks identify inconsistent metadata. They do not authenticate arbitrary edited records or protect borrowed arrays against in-place edits during saving.

## Axis membership

A grid records the active snapshot's conversion context. Resolve calibrated scalar range limits in the source frame and express them in the axis unit in the active frame, following [ADR-096](0096-measurement-boundaries.md). Treat a calculated coordinate column with a different calibration the same way before inferring edges or assigning particles. Keep all row positions, ignore masked data and preserve integer precision when the scale is unchanged.

An explicit edge or pair of bounds already declares the raw partition in the field units under [ADR-043](0043-volume-kernels-and-image-views.md). Reject conflicting calibration before stripping its units, including custom algorithm outputs. Consider only factors actually used by the unit. Bare boundaries and quantities with no independent calibration use the active frame. The reference snapshot cannot supply a missing target factor. A source at a known epoch can still set a limit on a physical axis without a target epoch. The final endpoint and gap conventions stay unchanged.

Advance Bin1D to recipe version 2. This also separates composed grids and measurements that consume their geometry. Recompute affected selections and products from their source data. Do not migrate old keys or move existing pins. Two identical spectra produced by a calculation and its replay only establish reproducibility. Verify the selected rows and channel masses independently.

## Borrowed arrays in a graph

A mask can wrap a live SimArray. NumPy's ordinary masked copy can retain its unit while losing its conversion factors. On a target with h = 1, a fully valid 2500 m/s/h measurement from h = 0.5 then becomes 2.5 km/s instead of 5 km/s. This also changes which particles a calculated coordinate selects.

Capture the underlying conversion factors when detaching a calibrated mask, reusing the existing representation for detached results. Copy the data and mask independently while preserving fill and hard-mask policy. Carry NumPy defaults implicitly through copies, recipes and storage. Passing a default such as 999999 as an explicit uint8 fill would truncate it to 63. Use the same execution revision for branches and owned measurement frames because both use this copy step. Advance branch_scope_version and measurement_scope_version to 2. Earlier pins remain readable and old method revisions cannot be silently reused.
