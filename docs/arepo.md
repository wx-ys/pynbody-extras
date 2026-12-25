# Read a region of a cosmological AREPO snapshot

[中文](arepo.zh-CN.md) · [Measurement index](../pynbodyext/properties/README.md) · [Stream a profile](grids_and_lightcones.md)

Choose an absolute physical center `center_kpc` with three coordinates and a directory containing one snapshot. A single HDF5 file or any numbered shard also works. The following example sums gas mass and star formation rate inside 30 physical kpc.

```python
from pynbodyext.properties import inspect_arepo, iter_arepo_particles

path = "output/snapdir_198"
fields = ("Masses", "StarFormationRate", "ParticleIDs")
info = inspect_arepo(path, fields=(*fields, "Coordinates"))
print(info.counts, info.boxsize_kpc, info.units, info.scales)

gas_mass = sfr = 0.0
for part in iter_arepo_particles(
    path, family="gas", fields=fields, center=center_kpc, radius="30 kpc",
    periodic=True, chunk_size=16384,
):
    gas_mass += float(part["Masses"].in_units("Msol").sum(dtype=float))
    sfr += float(part["StarFormationRate"].in_units("Msol yr^-1").sum(dtype=float))
print(gas_mass, sfr)
```

`inspect_arepo` checks numeric shard order, counts including high words, common header values, the requested columns, their shapes and their units without reading particle values. `info.counts` contains raw totals by particle type. The iterator repeats these checks before the first block and includes any implicit selection columns. Keep the snapshot unchanged while reading.

## Selection

- Use `radius` for an open sphere or `width` for a box with one or three full widths. The lower faces are included and the upper faces excluded. Bare lengths are physical kpc. Periodic selection uses the nearest image in the cubic box. Pass `periodic=False` to disable wrapping. Returned positions stay in the absolute physical frame.
- Selection uses particle centers. A cropped generator list can change Voronoi geometry or exclude overlapping kernels. Provide a larger source region for those calculations. The iterator scans coordinates in blocks of at most `chunk_size` rows, reads remaining fields only in matching blocks and retains source order. An empty region yields one empty typed block. An absent family raises an error.
- The six types are `gas`, `dm`, `lowres`, `tracer`, raw type 4, and `bh`. Integers 0 through 5 select the corresponding type. For type 4, `star` selects positive GFM_StellarFormationTime values and `wind` selects nonpositive values. Tracers support only TracerID and ParentID without spatial selection. ID columns keep their integer dtype.

## Units

Use the cosmological AREPO/TNG convention. Time is the scale factor a and HubbleParam is h. An explicit ComovingIntegrationOn of zero is rejected. For other conventions use [iter_hdf5_particles](../pynbodyext/extensions/properties/particle_chunks.py) with explicit raw units. The reader uses the header or parameter CGS units and AREPO reference constants of 3.085678e21 cm per kpc and 1.989e33 g per solar mass.

| Stored column | Physical output | Factor after conversion from code units |
| --- | --- | --- |
| Coordinates, CenterOfMass | kpc | a/h |
| Masses, HighResGasMass, GFM_InitialMass | Msol | 1/h |
| Density | Msol/kpc³ | h²/a³ |
| Velocities | km/s | √a |
| InternalEnergy | km²/s² | 1 |
| StarFormationRate | Msol/yr | Already physical |

A positive MassTable entry supplies a constant mass for a material family when Masses is absent. The reader rejects conflicting mass sources. Formation times, abundances, GFM_Metallicity, GFM_Metals and Machnumber are dimensionless. For additional fields provide the original units, for example `field_units={"Temperature": "K"}` for an actual temperature dataset. Include a and h powers when appropriate. The adapter does not derive temperature, infer halo identity or assign a cooling convention.
