# BUG-0038 · Preserve absorption line widths, spectral coverage and projected observation geometry

[Handoff](handoff.md) · [ADR-102](../../adr/0102-observation-inputs-and-geometry.md)

## Scope

Stage 4, fifth batch. Verify spectra, hot gas observations and single-plane lensing against physical controls. Keep the spectral window, selection, physical units and recorded geometry together. Work with synthetic sources and existing fixtures. No change to radiation transport, instrumental models, cosmology or native deposition.

## Reproduction

At 6563 Å use edges at offsets 0, 1, 10, 11 and 29 Å and transmissions 0.5, 1, 0.5 and 0.5. Changing the edge unit to metres moves the 5th percentile past an empty interval. The width expressed in equivalent wavelength changes from 27 to 18 Å. A valid masked PPV cube loses its unit when selecting pixels. A detached table redshift in kpc can pass the flux conversion. A masked wrapper around positive infinity in kelvin becomes a valid foreground key. Changing one input cell area after projection changes the mass reconstructed from the same lens from 3 to 13 solar masses.

## Acceptance

- [x] Verify the first crossing at all three absorption plateaus, on both sides of each cut, across subdivisions and coordinate units. Preserve equivalent widths and finite spectral windows.
- [x] Retain PPV weight units. Reject unknown membership and missing selected channels. Exclude data outside the requested aperture.
- [x] Parse physical redshifts consistently before calibration, recipe freezing and flux conversion. Recheck X-ray support, the SZ sign, collecting area and counted photons. Own the returned map edges and band labels.
- [x] Check critical surface density before assigning a foreground key. Test missing, wrapped, calibrated, finite and infinite inputs. Keep measured zero distinct from an unknown pixel or core.
- [x] Detach lensing geometry, preserve the relation between axis and edge labels and recover projected mass after changing the source. Verify recipe versions, replay and a portable round trip.

## Method

Reproduce on the merged baseline before changing implementations. Use analytical plateaus and synthetic maps, then run the existing data-backed, integration, documentation and full tests. Record limits in the handoff.

## Results for review

The 6563 Å example now has the same velocity width for both input units, corresponding to 27 Å under the adopted linear convention. In a two-pixel lens, editing a source area leaves the recovered mass at 3 solar masses. An unknown projected density remains unknown even for a foreground source.

All 103 new tests and 814 focused checks passed. The full local suite passed 11177 cases with 11 optional pandas skips, covered separately. See the [handoff](handoff.md) for the physical controls and limits. No external PostgreSQL run or instrumental calibration.

## Integration

Merged in [#197](https://github.com/wx-ys/pynbody-extras/pull/197) at `86ec610f`. The synthetic tests retain the intended spectral coverage and projected geometry. See the [integrated checks](../../design/measurement-replay.md).
