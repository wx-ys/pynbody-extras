# Read cosmological AREPO snapshots and regions

[中文](arepo.zh-CN.md) · [Measurement index](../pynbodyext/properties/README.md) · [Stream a profile](grids_and_lightcones.md)

## Lazy snapshots

Use the standard `pynbody.load` for ordinary files, including non-comoving AGORA. Opt into [load_arepo](../pynbodyext/snapshots/README.md) for cosmological runs with the code-unit convention below. It validates the file set and extends [pynbody's AREPO reader](https://pynbody.readthedocs.io/latest/reference/_autosummary/pynbody.snapshot.gadgethdf.html). Importing pynbodyext leaves ordinary reader selection unchanged.

The following example reads the first 10,000 material particles in a TNG snapshot with stored hydrogen fractions.

```python
from pynbodyext.snapshots import load_arepo

s = load_arepo("output/snapdir_099", take=slice(0, 10000))
gas = s.gas
ids = gas["iord"]
positions = gas["pos"].in_units("kpc")
neutral = gas["mNeutral"].in_units("Msol")
```

Omit `take` for the complete snapshot. A slice or increasing, distinct, zero-based indices address the material particle order, **not particle IDs**. Pynbody maps raw names (`Coordinates` to `pos`, `Velocities` to `vel`, `ParticleIDs` to `iord`, `InternalEnergy` to `u`, `Density` to `rho`). Its default DM family includes low-resolution material. Stars include winds. Select `s.star[s.star["aform"] > 0]` for formed stars. Type 3 tracers without ParticleIDs require the streaming interface.

Lazy arrays keep a and h in their units. Use `s.physical_units()` for persistent conversion including future reads. Pynbody chooses the coordinate dtype for mass, including constant masses. Check the [gas input table](../pynbodyext/snapshots/README.md) before requesting a species. A [TNG neutral abundance](https://www.tng-project.org/data/docs/specifications/) gives the total neutral reservoir. Atomic HI requires an explicit fraction or a [partition model](thermochemistry.md).

If you need a common column for every family, request it on the root first. For example, read `s["iord"]` before `s.gas["iord"]` so each view can share the same array. Loading families separately and then requesting the full column temporarily holds both the family arrays and their promoted result. Read just the family for family-only work.

`ParamSum("mass")` keeps the input unit. If a detached total still has a factor of h, use `total.in_units("Msol", **s.conversion_context())` with its original snapshot. Alternatively, call `s.physical_units()` before computing totals.

A mixed root cannot supply a gas-only field. For a threshold on such a field first enter the gas view, for example `gas[gas["mNeutral"] > 0]`. Both predicates of a calculator intersection run on the same input. Use a gas parent scope if a predicate itself needs gas fields.

## Bounded physical columns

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
- Streaming takes a raw PartType number from 0 to 5. The names `gas`, `dm`, `lowres`, `star` and `bh` denote types 0, 1, 2, 4 and 5 respectively. The stream's `dm` selects type 1 only. The live `s.dm` may span several raw types.
- Use `family="star"` or `family=4` for all type 4 rows. Under the TNG convention, add `sample="formed_stars"` for a positive formation factor or `sample="wind"` for a nonpositive one. Selected formation factors must be finite. The inspected counts always refer to raw types.
- Type 3 with ParticleIDs supports material columns and header masses. Type 3 with TracerID supports only TracerID and ParentID, without spatial selection. The `tracer` alias requires the latter layout. Ambiguous and inconsistent shards fail before streaming. Integer IDs keep their dtype.

## Units

Use the cosmological AREPO/TNG convention. Time is the scale factor a and HubbleParam is h. An explicit ComovingIntegrationOn of zero is rejected. For other conventions use [iter_hdf5_particles](../pynbodyext/products/particle_chunks.py) with explicit raw units. The reader uses the header or parameter CGS units and AREPO reference constants of 3.085678e21 cm per kpc and 1.989e33 g per solar mass.

| Stored column | Physical output | Factor after conversion from code units |
| --- | --- | --- |
| Coordinates, CenterOfMass | kpc | a/h |
| Masses, HighResGasMass, GFM_InitialMass | Msol | 1/h |
| Density | Msol/kpc³ | h²/a³ |
| Velocities | km/s | √a |
| InternalEnergy | km²/s² | 1 |
| StarFormationRate | Msol/yr | Already physical |

Both paths use pynbody's format aliases for standard columns, including Mass/Masses, Velocity/Velocities and the stellar formation time. A spelling may change between shards. The stream preserves requested keys and rejects conflicting sources or duplicate requests for one column. A positive MassTable entry supplies a constant mass for a material family when the mass dataset is absent.

Formation times, abundances, GFM_Metallicity, GFM_Metals, Machnumber and the gas mass fractions in the [gas guide](../pynbodyext/snapshots/README.md) are dimensionless. A stored Temperature is in K. A matching explicit declaration such as `field_units={"Temperature": "K"}` is still accepted. For additional fields provide the original units including a and h powers when appropriate. The iterator returns only requested columns. Keep halo identification and cooling conventions in the analysis.

## Replay

A path can also identify a native reader with different mass normalization or field definitions. The extension defaults to session-only identity. To persist results give the complete reader a distinct logical name and bind it again when reopening for new calculations.

```python
from pynbodyext import Database
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import ParamSum

root = load_arepo("output/snapdir_099")
with Database("results.sqlite") as db:
    db.bind_loader("cosmo-arepo-v1", load_arepo)
    obj = db.register(root, simulation="zoom", snapshot="099", loader="cosmo-arepo-v1")
    result = ParamSum("mNeutral").filter(FamilyFilter("gas")).run(obj)
```

For a partial load, bind a named loader that repeats the same `take` selection. Its name describes the reading rules. A separate digest records the ordered file rows. Reloading different rows fails before calculation. Record a new revision for changed file contents.
