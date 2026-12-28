# Snapshot readers and gas fields

[简体中文](README.zh-CN.md) · [Package map](../README.md) · [Maintenance](AGENTS.md) · [AREPO input](../../docs/arepo.md)

Use `pynbody.load(path)` for supported formats. Choose `load_arepo(path, take=...)` for checked cosmological AREPO units, split snapshots and lazy fields. Both return native snapshots. On any existing snapshot or selection, `with_gas_fields(sim)` makes an isolated pynbody copy on access. Leave the source unchanged while using that copy. For new data choose the class directly.

```python
import pynbody
from pynbody.array import SimArray
from pynbodyext.snapshots import GasFieldSnap, with_gas_fields

s = pynbody.new(gas=2, star=1, class_=GasFieldSnap)
s["mass"] = SimArray([20., 40., 10.], "Msol")
s.gas["GFM_Metals"] = [[0.75, 0.25], [0.5, 0.5]]
s.gas["NeutralHydrogenAbundance"] = [0.5, 1.]
assert s.gas["mNeutral"].in_units("Msol").tolist() == [7.5, 20.]
fork = with_gas_fields(s)
fork.gas["mass"][0] *= 2
assert fork.gas["mNeutral"][0] == 15 and s.gas["mNeutral"][0] == 7.5
```

## Field definitions

Use `s.gas[name]` on a mixed snapshot, or `s[name]` on a gas-only root. A selection uses the parent gas cache and preserves its selected order and multiplicities. The table gives physical units before a persistent `physical_units()` conversion. Use `.in_units(...)` for a specific output unit.

| Fields | Required inputs and interpretation |
| --- | --- |
| `mH` (Msol), `nH` (cm⁻³) | `GFM_Metals[:, 0]` gives the hydrogen mass fraction. Multiply by `mass` for mass or by `rho` and divide by the proton mass for nuclei per volume. |
| `mNeutral` (Msol) | `mH` times `NeutralHydrogenAbundance`, the fraction of hydrogen in the total neutral reservoir. |
| `mHI`, `nHI` | `HIMassFraction` of gas mass. Multiply by gas mass or by gas density divided by the proton mass. |
| `mH2`, `nH2` | `H2IMassFraction` of gas mass includes both nuclei. Count molecules using twice the proton mass. |
| `mHII`, `nHII` | Prefer the explicit gas mass fraction `HIIMassFraction`. Otherwise multiply `mH` or `nH` by one minus `NeutralHydrogenAbundance`. |
| `temp_ideal` (K) | Monatomic energy-equivalent temperature from stored `u`, `ElectronAbundance` per H nucleus and the GFM hydrogen fraction. Effective equation-of-state energy can differ from kinetic heat. |

All species masses use Msol and number densities use cm⁻³. Each definition reads only its inputs. Use [GasSpecies, HydrogenPartition or IonizationEquilibrium](../../docs/thermochemistry.md) for joint budgets, alternative columns, molecular models or thermal policy. In particular a TNG neutral fraction alone does not determine atomic HI. `temp`, `rho` and other native names retain their pynbody definitions.

## Ownership and edits

The table describes the local recipes. A package can register model-based definitions of the same names directly on SimSnap. For example, AnastrisTNG may provide `mHI`, `mH2` and `nH`. Finish importing readers before accessing derived arrays. Use `s.find_deriving_function("mHI")` to inspect the selected recipe and `s.gas.is_derived_array("mHI")` after reading to distinguish a cached derivation from a supplied column. Keep registrations fixed during use and replay.

- Registration is scoped to this subclass and its forks. Stored values win. Native or reader-specific recipes take precedence over a same-named extension. A derived gas column cannot be merged with a stored sibling column. A mixed root cannot replace stored gas density with a global estimate.
- A missing input raises `KeyError`. Invalid units, shapes or fractions fail validation. A previously cached SPH or thermal estimate cannot substitute for a required stored input. Supply physical inputs explicitly.
- Pynbody caches each derived array as read-only. Edit the named input through its SimArray and request the result again. To discard a gas-only cache on a mixed snapshot, use the owning view, for example `del s.gas["mH"]`. Removing an intermediate also invalidates its dependents. Raw NumPy writes, manually changing unit labels or editing cosmological properties bypass array dependency tracking. Use a fresh snapshot for another frame or epoch.
- Ordinary path-based persistence cannot reconstruct these field and unit choices. Bind a named loader for [database replay](../../docs/arepo.md). Use a distinct loader ID for each selection or convention.
