"""Physical contracts for equilibrium, molecular budgets and downstream gas measurements."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray
from scipy.optimize import brentq

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import (
    CGMProfile,
    ColumnDensity,
    FreeFallProfile,
    GasProjection,
    GasSpecies,
    HaloEquilibrium,
    HydrogenPartition,
    IonizationEquilibrium,
    PlanarTransport,
    RadialMassFlux,
    RadialTransport,
    Sightline,
    SightlineAbsorption,
    SpeciesBudget,
    SpectroscopicTemperature,
    XRayBands,
    ionization_table,
    xray_band_table,
)

MP = units.m_p.in_units("g")


@pytest.fixture
def gas():
    g = pynbody.new(gas=4)
    g["pos"].units, g["mass"].units, g["vel"].units = "kpc", "Msol", "km s^-1"
    g["x"][:] = [0.2, 0.4, 1, 1.5]
    g["z"][:] = [0.02, 0.04, 0.1, 0.15]
    g["vel"][:] = [[2, 0, 1], [-3, 0, 2], [4, 0, -4], [0, 0, 1]]
    g["mass"][:] = [2, 4, 1, 8]
    g["rho"] = SimArray(MP / 0.7 * np.array([1e-4, 1e-2, 1, 100]), "g cm^-3")
    g["temp"] = SimArray([1e4, 2e4, 1e5, 1e6], "K")
    g["smooth"] = SimArray(np.full(4, 0.2), "kpc")
    g["u"] = SimArray([1e12, 2e12, 3e12, 4e12], "erg g^-1")
    g["elements"] = SimArray(np.tile([0.7, 0.28, 0.012, 0.008], (4, 1)), "1")
    g["neutral"] = SimArray([0.0, 0.25, 0.5, 1.0], "1")
    g["molecular"] = SimArray([0.0, 0.125, 0.25, 1.0], "1")
    return g


def conserved(data):
    np.testing.assert_allclose(data["nHI"] + data["nHII"] + 2 * data["nH2"], data["nH"], rtol=2e-14)
    np.testing.assert_allclose(data["nNeutral"], data["nHI"] + 2 * data["nH2"], rtol=2e-14)
    np.testing.assert_allclose(data["mHI"] + data["mHII"] + data["mH2"], data["mH"], rtol=2e-14)
    np.testing.assert_allclose(data["mNeutral"], data["mHI"] + data["mH2"], rtol=2e-14)
    np.testing.assert_allclose(data["fHI"] + data["fHII"] + data["fH2"], 1)
    np.testing.assert_allclose(data["XHI"] + data["XHII"] + data["XH2"], 0.7)


@pytest.mark.parametrize("rate", [0, 1e-14, 1e-10])
def test_hydrogen_matches_independent_balance_root(gas, rate):
    model = IonizationEquilibrium(("elements", 0), photo_rate=rate)
    out = model(gas)
    np.testing.assert_allclose(out["nH"], GasSpecies(("elements", 0))(gas)["nH"])
    for i, (n, t) in enumerate(zip(np.asarray(out["nH"]), np.asarray(gas["temp"]), strict=True)):
        q = 315614 / t
        recomb = 1.269e-13 * q**1.503 / (1 + (q / 0.522) ** 0.47) ** 1.923
        ion = 1.17e-10 * np.sqrt(t) * np.exp(-157809 / t) / (1 + np.sqrt(t / 1e5))
        if rate == 0:
            expected = recomb / (recomb + ion)
        else:

            def balance(f, ion=ion, n=n, recomb=recomb):
                return (rate + ion * n * (1 - f)) * f - recomb * n * (1 - f) ** 2

            expected = brentq(balance, 0, 1, xtol=1e-30)
        assert out["fHI"][i] == pytest.approx(expected, rel=2e-12, abs=1e-24)
    np.testing.assert_allclose(out["nHI"] + out["nHII"], out["nH"])
    np.testing.assert_allclose(out["ne"], out["nHII"])
    np.testing.assert_allclose(out["electron_abundance"], out["fHII"])
    np.testing.assert_allclose(out["mHI"] + out["mHII"], 0.7 * gas["mass"])


def test_shielding_background_local_rate_and_low_redshift_fit(gas):
    gas["local"] = SimArray([0, 0, 0, 1e-12], "s^-1")
    model = IonizationEquilibrium(0.7, background="HM12", redshift=2, shielding="rahmati13", local_rate="local")
    out = model(gas)
    t = np.asarray(gas["temp"])
    ratio = np.asarray(out["nH"]) / (6.73e-3 * (2.61 / 2.49) ** (-2 / 3) * (t / 1e4) ** 0.17 * 0.898 ** (2 / 3))
    expected = 8.98e-13 * (0.98 * (1 + ratio**1.64) ** -2.28 + 0.02 * (1 + ratio) ** -0.84)
    np.testing.assert_allclose(out["photo_rate"].in_units("s^-1"), expected + np.asarray(gas["local"]), atol=0)
    z0 = IonizationEquilibrium(0.7, background="HM01", redshift=0, shielding="rahmati13_z0")(gas)
    ratio = np.asarray(z0["nH"]) / 10**-2.56
    np.testing.assert_allclose(
        z0["photo_rate"], 8.34e-14 * (0.99 * (1 + ratio**2.83) ** -1.86 + 0.01 * (1 + ratio) ** -0.51)
    )
    with pytest.raises(ValueError, match="redshift"):
        IonizationEquilibrium(0.7, background="FG09", redshift=6)(gas)


@pytest.mark.parametrize("background", [None, "HM01"])
def test_hydrogen_relaxation_time_is_the_inverse_local_restoring_slope(gas, background):
    gas["temp"][:] = [12000, 15000, 20000, 25000]
    gas["rho"][:] = MP / 0.7 * np.geomspace(0.1, 50, 4)
    options = {} if background is None else {"redshift": 0, "shielding": "rahmati13_z0", "local_rate": 1e-15}
    model = IonizationEquilibrium(0.7, background=background, **options)
    data = model(gas)
    x = np.asarray(data["fHII"])
    photo, n, t = (np.asarray(data[k]) for k in ("photo_rate", "nH", "temperature"))
    q = 315614 / t
    alpha = 1.269e-13 * q**1.503 / (1 + (q / 0.522) ** 0.47) ** 1.923
    beta = 1.17e-10 * np.sqrt(t) * np.exp(-157809 / t) / (1 + np.sqrt(t / 1e5))

    def derivative(ionized):
        ne = n * ionized
        return (photo + beta * ne) * (1 - ionized) - alpha * ne * ionized

    step = 1e-5
    slope = (derivative(x + step) - derivative(x - step)) / (2 * step)
    assert (slope < 0).all()
    tau = data["hydrogen_relaxation_time"]
    np.testing.assert_allclose(tau.in_units("s"), -1 / slope, rtol=1e-9, atol=0)
    selector = model.field("hydrogen_relaxation_time")
    np.testing.assert_allclose(CalculatorBase.from_key(selector.signature_key)(gas), tau)


def test_zero_linear_damping_and_no_timescale_from_fractions_alone(gas):
    gas["temp"][:] = 10
    with np.errstate(divide="raise", over="raise"):
        result = IonizationEquilibrium(0.7)(gas)
    assert np.isposinf(result["hydrogen_relaxation_time"]).all()
    grid = ionization_table({"T": [10]}, {"HI": [1], "HII": [0]}, source="test", equilibrium="CIE")
    model = IonizationEquilibrium(0.7, table=grid)
    assert "hydrogen_relaxation_time" not in model(gas)
    with pytest.raises(ValueError, match="hydrogen_relaxation_time"):
        model.field("hydrogen_relaxation_time")


def test_extremes_keep_the_trace_population(gas):
    gas["rho"][:] = MP / 0.7 * np.array([1e-25, 1e-9, 1e8, 1e20])
    gas["temp"][:] = [1e9, 1e5, 3, 10]
    out = IonizationEquilibrium(0.7, photo_rate=1e-12)(gas)
    for key in ("fHI", "fHII"):
        assert np.all((out[key] > 0) & (out[key] <= 1))
    assert out["fHI"][0] < 1e-25
    np.testing.assert_allclose(out["fHII"] + out["fHI"], 1)


def test_stored_and_recomputed_partitions(gas):
    params = {"hydrogen_fraction": ("elements", 0), "molecular": "stored", "molecular_fraction": "molecular"}
    stored = HydrogenPartition("neutral", **params)
    keys = set(gas.keys())
    data = CalculatorBase.from_key(stored.signature_key)(gas)
    assert keys == set(gas.keys())
    conserved(data)
    np.testing.assert_allclose(data["mH2"].in_units("Msol"), [0, 0.35, 0.175, 5.6])
    np.testing.assert_allclose(data["fHI"], [0, 0.125, 0.25, 0])
    gas["atomic"] = gas["neutral"] - gas["molecular"]
    atomic = HydrogenPartition("atomic", neutral_basis="atomic", **params)(gas)
    for key in data:
        np.testing.assert_allclose(data[key], atomic[key])
    equilibrium = IonizationEquilibrium(0.7, photo_rate=1e-13)
    out = HydrogenPartition(equilibrium, molecular="gk11", length=100, metallicity=0.0134, radiation=1.0)(gas)
    conserved(out)
    np.testing.assert_allclose(out["fNeutral"], equilibrium(gas)["fHI"])
    gas["molecular"][1] = 0.5
    with pytest.raises(ValueError, match="neutral"):
        stored(gas)


@pytest.mark.parametrize("model", ["gk11", "gd14"])
def test_neutral_column_length_and_resolution(gas, model):
    dust = np.array([1, 0, 0.01, 1.0])
    gas["dust"] = SimArray(dust, "1")
    gas["path"] = SimArray(np.full(4, 0.1), "kpc")
    gas["column"] = SimArray(
        np.asarray(gas["neutral"]) * np.array([1e-4, 1e-2, 1, 100]) * units.pc.in_units("cm") * 100, "cm^-2"
    )
    opts = {"hydrogen_fraction": 0.7, "molecular": model, "radiation": 1.0, "dust_ratio": "dust"}
    if model == "gd14":
        opts["resolution"] = 100
    a = HydrogenPartition("neutral", length="path", **opts)(gas)
    b = HydrogenPartition("neutral", column="column", **opts)(gas)
    for key in a:
        np.testing.assert_allclose(a[key], b[key])
    conserved(a)
    assert a["fH2"][0] == a["fH2"][1] == 0
    assert 0 < a["fH2"][2] < a["fH2"][3] < 1
    sigma = float(gas["column"][3]) * MP * units.pc.in_units("cm") ** 2 / units.Msol.in_units("g")
    if model == "gk11":
        s = 0.04 / (1 + 0.0015 * np.log1p(3**1.7))
        g = (1 + 2 * s + s * s) / (1 + s)
        threshold = 20 * np.log1p(g * (1 / 15) ** (4 / 7)) ** (4 / 7) / np.sqrt(2)
        expected = (1 + threshold / sigma) ** -2
    else:
        u = np.sqrt(0.101)
        threshold = 50 * u / (np.hypot(1, 0.17 * 1.5) * (1 + 1.69 * u))
        expected = 1 / (1 + (threshold / sigma) ** (0.5 + 1 / (1 + np.sqrt(1 / 600))))
    assert a["fH2"][-1] == pytest.approx(expected)


def test_internal_energy_and_eos_policy(gas):
    gas["sf"] = SimArray([0, 0, 1, 2], "Msol yr^-1")
    gas["xe"] = np.array([0, 0.2, 0.8, 1.1])
    opts = {"temperature_field": None, "thermal_field": "u", "electron_abundance": "xe", "star_forming_field": "sf"}
    with pytest.raises(ValueError, match="star.forming"):
        IonizationEquilibrium(0.7, **opts)(gas)
    out = IonizationEquilibrium(0.7, eos_temperature=1e4, **opts)(gas)
    mu = 4 * MP / (1 + 3 * 0.7 + 4 * 0.7 * np.asarray(gas["xe"]))
    t = 2 / 3 * np.asarray(gas["u"]) * mu / units.k.in_units("erg K^-1")
    t[2:] = 1e4
    np.testing.assert_allclose(out["temperature"].in_units("K"), t)
    np.testing.assert_array_equal(out["eos_replaced"], [False, False, True, True])
    assert gas["temp"][-1] == 1e6


def metal_model():
    table = ionization_table(
        {"log_T": [4, 6], "log_nH": [-4, 2]},
        {
            "OVI": [[-6, -4], [-4, -2]],
            "CIV": np.full((2, 2), 0.25),
            "electron_abundance": np.full((2, 2), 1.2),
            "cooling": np.full((2, 2), 5e-23),
            "heating": np.full((2, 2), 2e-23),
        },
        log_fields=("OVI",),
        source="synthetic",
        equilibrium="PIE",
        background="example",
    )
    return IonizationEquilibrium(
        ("elements", 0), table=table, elements={"O": ("elements", 2), "C": ("elements", 3)}, thermal_field="u"
    )


def test_metals_electrons_and_gross_rates(gas):
    model = metal_model()
    data = CalculatorBase.from_key(model.signature_key)(gas)
    np.testing.assert_allclose(data["mCIV"].in_units("Msol"), 0.25 * 0.008 * gas["mass"])
    np.testing.assert_allclose(
        data["nOVI"], np.asarray(data["fOVI"]) * np.asarray(gas["rho"]) * 0.012 / (15.999 * 1.66053906660e-24)
    )
    np.testing.assert_allclose(data["ne"], data["nH"] * 1.2)
    scale = np.asarray(data["nH"]) ** 2 / np.asarray(gas["rho"])
    for k, v in {"radiative_cooling": 5, "radiative_heating": 2, "cooling_rate": 3, "heating_rate": 0}.items():
        np.testing.assert_allclose(data[k].in_units("erg g^-1 s^-1"), scale * v * 1e-23)
    np.testing.assert_allclose(data["cooling_time"].in_units("s"), np.asarray(gas["u"]) / (scale * 3e-23))


def test_replay_and_composition_on_repeated_gas_rows(gas):
    model = metal_model()
    field = model.field
    components = {
        "mass": SpeciesBudget(model),
        "shell": SpeciesBudget(model, [0, 1, 2]),
        "cgm": CGMProfile(
            [0, 1, 2],
            electron_field=field("ne"),
            hydrogen_field=field("nH"),
            cooling_time_field=field("cooling_time"),
            temperature_field=field("temperature"),
        ),
        "columns": ColumnDensity(Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[-1, 1]), field("nOVI")),
        "ray": Sightline(
            [0, 0, 0],
            [2, 0, 0],
            field("nOVI"),
            velocity_edges=[-500, 500],
            thermal_broadening=True,
            atomic_mass="16 m_p",
            temperature_field=field("temperature"),
        ),
        "radial": RadialTransport([0, 1, 2], mass_field=field("mOVI")),
        "wind": PlanarTransport([0, 1], mass_field=field("mOVI")),
        "flux": RadialMassFlux(0, 2, mass_field=field("mOVI")),
    }
    plan = Pipeline(components)
    replay = CalculatorBase.from_key(plan.signature_key)
    assert replay.signature_key == plan.signature_key
    g = gas[[3, 0, 2, 0]]
    codec = ValueCodec(portable_only=True)
    out = codec.decode(codec.encode(replay(g)))
    expected = model(g)
    np.testing.assert_allclose(out["mass"]["mOVI"], expected["mOVI"].sum())
    np.testing.assert_allclose(out["shell"]["mOVI"], [expected["mOVI"][[1, 3]].sum(), expected["mOVI"][[0, 2]].sum()])
    # Each shell flux is divided by its width. The combined flux is
    # the width-weighted average, and must agree with the particle sum.
    xyz, vel = np.asarray(g["pos"]), np.asarray(g["vel"].in_units("kpc yr^-1"))
    vr = np.sum(xyz * vel, axis=1) / np.linalg.norm(xyz, axis=1)
    combined = np.dot(vr, np.asarray(expected["mOVI"])) / 2
    np.testing.assert_allclose(out["radial"]["mass_flux"].mean(), combined)
    np.testing.assert_allclose(out["flux"], combined)
    np.testing.assert_allclose(out["ray"]["velocity_column"].sum(), out["ray"]["column_density"])
    column = out["columns"]
    count = (column["column_density"] * column["pixel_area"].in_units("cm^2")).sum()
    np.testing.assert_allclose(count * (15.999 * 1.66053906660e-24), expected["mOVI"].in_units("g").sum())
    gas["oxygen"] = model(gas)["mOVI"]
    np.testing.assert_allclose(out["wind"]["mass_flux"], PlanarTransport([0, 1], mass_field="oxygen")(g)["mass_flux"])


def test_comoving_species_columns_and_transport_recover_physical_budgets(gas):
    gas.properties.update(a=0.42, h=0.674)
    model = metal_model()
    edges = SimArray([0.0, 1.0, 2.0], "kpc")
    rows = [3, 1, 0, 2, 0]

    def measure():
        kpc = units.kpc.ratio(gas["pos"].units, **gas.conversion_context())
        sky = Bin1D("x", edges=[0, kpc, 2 * kpc]) @ Bin1D("y", edges=[-kpc, kpc])
        plan = Pipeline(
            {
                "shell": SpeciesBudget(model, edges),
                "ions": ColumnDensity(sky, model.field("nOVI")),
                "flow": RadialTransport(edges, mass_field=model.field("mOVI")),
                "fraction": RadialTransport(edges, metal_fraction_field=model.field("XOVI")),
                "ray": Sightline([0, 0, 0], [2, 0, 0], model.field("nOVI"), velocity_edges=[-100, 0, 100]),
            }
        )
        return CalculatorBase.from_key(plan.signature_key)(gas[rows])

    physical = measure()
    for key, unit in {
        "pos": "Mpc a h^-1",
        "rho": "Msol kpc^-3 a^-3 h^2",
        "mass": "1e10 Msol h^-1",
        "smooth": "kpc a h^-1",
        "u": "km^2 s^-2",
        "vel": "km s^-1 a^1/2",
    }.items():
        gas[key].convert_units(unit)
    comoving = measure()
    for group, key in (
        ("shell", "mOVI"),
        ("ions", "column_density"),
        ("flow", "mass_flux"),
        ("ray", "velocity_column"),
    ):
        np.testing.assert_allclose(comoving[group][key], physical[group][key], rtol=1e-12, atol=0)
    np.testing.assert_allclose(comoving["fraction"]["metal_mass_flux"], comoving["flow"]["mass_flux"], rtol=1e-12)
    image = comoving["ions"]
    particles = np.sum(image["column_density"] * image["pixel_area"].in_units("cm^2"))
    np.testing.assert_allclose(particles * (15.999 * 1.66053906660e-24), comoving["shell"]["mOVI"].in_units("g").sum())


def test_invalid_roles_and_duplicate_corrections(gas):
    model = metal_model()
    for key in ("nHI", "nSiIV", "mH2"):
        with pytest.raises(ValueError):
            model.field(key)
    with pytest.raises(ValueError):
        RadialTransport([0, 1], mass_field=model.field("nOVI"))
    with pytest.raises(ValueError):
        Sightline([0, 0, 0], [1, 0, 0], model.field("mOVI"))
    with pytest.raises(ValueError):
        SpeciesBudget(model.filter(FamilyFilter("gas")))
    with pytest.raises(ValueError):
        IonizationEquilibrium(0.7, table=model.table, shielding="rahmati13")
    with pytest.raises(ValueError):
        IonizationEquilibrium(0.7, background="HM12", photo_rate=1e-12)
    with pytest.raises(ValueError):
        HydrogenPartition(
            "neutral", hydrogen_fraction=0.7, molecular="gk11", length=30, column=1e21, dust_ratio=1, radiation=1
        )
    with pytest.raises(KeyError):
        IonizationEquilibrium(0.7, temperature_field="missing")(gas)
    with pytest.raises(KeyError):
        HydrogenPartition("missing", hydrogen_fraction=0.7)(gas)


def test_joint_hydrogen_table_cannot_be_split_twice(gas):
    table = ionization_table(
        {"log_T": [4, 6]},
        {"HI": [0.1, 0.3], "HII": [0.4, 0.7], "H2": [0.5, 0]},
        source="synthetic",
        equilibrium="PIE",
        background="UV",
        shielded=True,
    )
    joint = IonizationEquilibrium(0.7, table=table)
    conserved(joint(gas))
    with pytest.raises(ValueError, match="molecul"):
        HydrogenPartition(joint, molecular="stored", molecular_fraction="molecular")


def test_empty_and_mixed_selections(gas):
    dry = pynbody.new(dm=2)
    for model in (metal_model(), HydrogenPartition("neutral", hydrogen_fraction=0.7), IonizationEquilibrium(0.7)):
        full, empty = model(gas), model(dry)
        assert full.keys() == empty.keys()
        for key in full:
            assert empty[key].shape == (0,)
            assert getattr(full[key], "units", None) == getattr(empty[key], "units", None)


def test_mixed_halo_and_hot_observables_use_the_same_eos_temperature(gas):
    sim = pynbody.new(gas=len(gas), dm=1)
    for key in ("mass", "pos", "vel"):
        sim[key].units = gas[key].units
        sim.gas[key][:] = gas[key]
    sim.dm["mass"][:] = 50
    for key in ("rho", "temp"):
        sim.gas[key] = gas[key].copy()
    sim.gas["flag"] = np.array([1, 0, 0, 0])
    sim.gas["kinetic"] = SimArray([2e5, 2e4, 1e5, 1e6], "K")
    model = IonizationEquilibrium(0.7, photo_rate=1e-13, star_forming_field="flag", eos_temperature=2e5)
    bins = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[-1, 1])
    table = xray_band_table([1e4, 1e6], [0.5, 1.5], [[1.0], [9.0]], bands={"soft": (0.5, 1.5)})

    def observables(temp):
        fields = {"electron_field": model.field("ne"), "hydrogen_field": model.field("nH"), "temperature_field": temp}
        hot = Pipeline(
            {
                "sz": GasProjection(bins, **fields),
                "spec": SpectroscopicTemperature(min_temperature=1e4, radial_edges=[0, 1, 2], **fields),
                "xray": XRayBands(table, hardness=None, **fields),
            }
        ).filter(FamilyFilter("gas"))
        halo = HaloEquilibrium(
            [0, 1, 2], cosmic_baryon_fraction=0.16, mean_molecular_weight=0.6, temperature_field=temp
        )
        return Pipeline({"hot": hot, "halo": halo, "gas": SpeciesBudget(model)})

    recipe = observables(model.field("temperature"))
    actual = CalculatorBase.from_key(recipe.signature_key)(sim)
    expected = observables("kinetic")(sim)
    for key, output in (("sz", "compton_y"), ("spec", "spectroscopic_temperature")):
        np.testing.assert_allclose(actual["hot"][key][output], expected["hot"][key][output])
    np.testing.assert_allclose(
        actual["hot"]["xray"]["bands"]["soft"]["luminosity"], expected["hot"]["xray"]["bands"]["soft"]["luminosity"]
    )
    np.testing.assert_allclose(actual["halo"]["pressure"], expected["halo"]["pressure"])
    np.testing.assert_allclose(actual["gas"]["mH"], 0.7 * gas["mass"].sum())
    with pytest.raises(ValueError):
        XRayBands(table, hardness=None, temperature_field=model.field("ne"))


def test_hydrogen_radiative_processes_and_sign_convention(gas):
    gas["heat"] = SimArray([4, 0, 3, 5], "eV")
    gas["temp"][0] = 5000
    opts = {"photo_rate": 1e-13, "heat_per_ionization": "heat", "thermal_field": "u"}
    model = IonizationEquilibrium(0.7, **opts)
    out = CalculatorBase.from_key(model.signature_key)(gas)
    t = np.asarray(gas["temp"])
    rho = np.asarray(gas["rho"])
    electrons, hi, hii = (np.asarray(out[key]) for key in ("ne", "nHI", "nHII"))
    expected_heat = np.asarray(gas["heat"].in_units("erg")) * hi * 1e-13 / rho
    # Evaluate the four processes separately in volumetric units.
    excitation = 7.5e-19 * np.exp(-118348 / t) / (1 + np.sqrt(t / 1e5)) * electrons * hi
    recomb = 1.778e-29 * t * (315614 / t) ** 1.965 / (1 + (315614 / (0.541 * t)) ** 0.502) ** 2.697
    free = 1.42e-27 * np.sqrt(t) * (1.1 + 0.34 * np.exp(-((5.5 - np.log10(t)) ** 2) / 3))
    # At equilibrium, collisional events are recombinations minus photoionizations.
    alpha = 1.269e-13 * (315614 / t) ** 1.503 / (1 + (315614 / (0.522 * t)) ** 0.47) ** 1.923
    collision = (alpha * electrons * hii - 1e-13 * hi) * (13.6 * units.eV.in_units("erg"))
    expected_loss = (excitation + collision + (free + recomb) * electrons * hii) / rho
    np.testing.assert_allclose(out["radiative_cooling"], expected_loss, rtol=1e-11, atol=0)
    np.testing.assert_allclose(out["radiative_heating"], expected_heat, atol=0)
    np.testing.assert_allclose(out["cooling_rate"], expected_loss - expected_heat, atol=0)
    assert out["heating_rate"][0] > 0 and np.isnan(out["cooling_time"][0])
    assert np.isfinite(out["cooling_time"][-1])
    assert set(out) == set(model(pynbody.new(dm=1)))
    assert "cooling_rate" not in IonizationEquilibrium(0.7, photo_rate=1e-13)(gas)
    with pytest.raises(ValueError):
        IonizationEquilibrium(0.7, heat_per_ionization=-1)
    with pytest.raises(ValueError):
        IonizationEquilibrium(0.7, table=metal_model().table, heat_per_ionization=4)


def test_boolean_eos_marker_never_divides_effective_energy_by_kinetic_loss(gas):
    gas["flag"] = np.array([False, True, False, False])
    model = IonizationEquilibrium(
        0.7, heat_per_ionization=0, star_forming_field="flag", eos_temperature=1e4, thermal_field="u"
    )
    out = model(gas)
    np.testing.assert_array_equal(out["eos_replaced"], gas["flag"])
    assert out["temperature"][1] == 1e4 and out["cooling_rate"][1] > 0
    np.testing.assert_array_equal(np.isnan(out["cooling_time"]), gas["flag"])


def test_rate_consumers_preserve_eos_exclusions_and_use_their_own_energy(gas, monkeypatch):
    gas["flag"] = np.array([False, True, False, True])
    gas["other_energy"] = 2 * gas["u"]
    model = IonizationEquilibrium(
        0.7, heat_per_ionization=0, star_forming_field="flag", eos_temperature=1e4, thermal_field="u"
    )
    fields = {"electron_field": model.field("ne"), "hydrogen_field": model.field("nH")}
    consumers = {
        "freefall": lambda **kw: FreeFallProfile(**kw),
        "cgm": lambda **kw: CGMProfile([0, 1, 2], **fields, **kw),
        "halo": lambda **kw: HaloEquilibrium([0, 1, 2], cosmic_baryon_fraction=0.16, **kw),
    }
    plan = {"rate": model.field("cooling_rate")}
    for key, calculator in consumers.items():
        plan[key] = calculator(cooling_time_field=model.field("cooling_time"))
        plan[key + "_rate"] = calculator(cooling_rate_field=plan["rate"], thermal_field="other_energy")
    original = IonizationEquilibrium.calculate
    calls = []

    def recorded(self, sim, params=None):
        calls.append(len(sim.gas))
        return original(self, sim, params)

    monkeypatch.setattr(IonizationEquilibrium, "calculate", recorded)
    sample = gas[[1, 0, 2, 1, 3]]
    out = CalculatorBase.from_key(Pipeline(plan).signature_key)(sample)
    assert calls == [len(sample)]
    assert np.all(out["rate"] > 0)
    for key in consumers:
        direct, via_rate = out[key], out[key + "_rate"]
        np.testing.assert_allclose(via_rate["cooling_time"], 2 * direct["cooling_time"], equal_nan=True)
        if key != "freefall":
            np.testing.assert_allclose(via_rate["cooling_mass_fraction"].ravel(), [2 / 10, 1 / 9])


def test_masked_rate_and_time_exclude_the_same_out_of_grid_rows(gas):
    table = ionization_table(
        {"T": [1e4, 1e5]}, {"cooling": [1e-22] * 2, "heating": [0, 0]}, source="fixture", equilibrium="CIE"
    )
    for policy in ("clip", "nan"):
        model = IonizationEquilibrium(0.7, table=table, bounds=policy, thermal_field="u")
        via_rate = FreeFallProfile(cooling_rate_field=model.field("cooling_rate"))(gas)["cooling_time"]
        np.testing.assert_allclose(via_rate, model(gas)["cooling_time"], equal_nan=True)
        assert np.isnan(via_rate[-1]) == (policy == "nan")


@pytest.mark.parametrize("sign", [1, -1])
def test_nearly_balanced_thermal_terms_retain_the_net_sign(gas, sign):
    low = 1e-22
    high = np.nextafter(low, np.inf)
    cool, heat = (high, low) if sign > 0 else (low, high)
    table = ionization_table(
        {"T": np.asarray(gas["temp"])},
        {"cooling": [cool] * 4, "heating": [heat] * 4},
        source="matched terms",
        equilibrium="PIE",
        background="example",
    )
    out = IonizationEquilibrium(0.7, table=table, thermal_field="u")(gas)
    expected = (cool - heat) * np.asarray(out["nH"]) ** 2 / np.asarray(gas["rho"])
    np.testing.assert_allclose(out["cooling_rate"], expected, atol=0, rtol=1e-14)
    np.testing.assert_allclose(out["heating_rate"], np.maximum(-expected, 0), atol=0, rtol=1e-14)
    np.testing.assert_array_equal(np.isfinite(out["cooling_time"]), sign > 0)


@pytest.mark.parametrize("z, direction", [(0.0, np.inf), (5.0, 0.0)])
def test_background_endpoint_roundoff_in_inferred_scale_factor(gas, z, direction):
    gas.properties["a"] = np.nextafter(1 / (1 + z), direction)
    inferred = IonizationEquilibrium(0.7, background="HM12")(gas)
    explicit = IonizationEquilibrium(0.7, background="HM12", redshift=z)(gas)
    np.testing.assert_allclose(inferred["photo_rate"], explicit["photo_rate"], atol=0, rtol=1e-14)
    gas.properties["a"] = 1 / (1 + z + (1e-7 if z else -1e-7))
    with pytest.raises(ValueError, match="redshift"):
        IonizationEquilibrium(0.7, background="HM12")(gas)


def test_dense_molecular_fit_and_dust_free_limit(gas):
    gas["Z"] = np.array([0.02, 0.0, 1e-10, 0.0199])
    model = HydrogenPartition("neutral", hydrogen_fraction=0.7, molecular="polzin24", metallicity="Z", radiation=1)
    out = model(gas)
    conserved(out)
    np.testing.assert_array_equal(out["fH2"][:2], 0)
    assert np.isfinite(out["fH2"]).all()
    tr = -53.9 - (34.7 - 2.25) * np.log10(0.0199) + 5
    fm = 1 - np.exp(-6 * 3.5e-17 * 5**1.3 * 100 * units.Myr.in_units("s"))
    fmax = fm / (2 - fm)
    assert out["fH2"][3] == pytest.approx(fmax / (1 + fmax * np.exp(7.42) * (tr / 100) ** 7.6))
    gas["neutral"][3] = 0.4
    assert model(gas)["fH2"][3] == pytest.approx(0.4 * out["fH2"][3])
    dark = HydrogenPartition("neutral", hydrogen_fraction=0.7, molecular="gk11", dust_ratio=1, length=100, radiation=0)
    np.testing.assert_allclose(dark(gas)["fH2"], gas["neutral"])


@pytest.mark.parametrize("model", ["gk11", "gd14", "polzin24"])
def test_molecular_saturation_keeps_the_trace_atomic_column(gas, model):
    gas["rho"][:] = 2e4 * MP / 0.7
    opts = {"molecular": model, "radiation": 1.0, "hydrogen_fraction": 0.7}
    if model == "polzin24":
        opts["metallicity"] = 0.0199
        transition = -53.9 - (34.7 - 2.25) * np.log10(0.0199) + 5
        # Here the difference between the asymptotic maximum and unity is < 10^-400.
        trace = np.exp(7.42) * (transition / 2e4) ** 7.6
    else:
        opts.update(column=1e40, dust_ratio=1.0)
        sigma = 1e40 * MP * units.pc.in_units("cm") ** 2 / units.Msol.in_units("g")
        if model == "gd14":
            opts["resolution"] = 100
            u = np.sqrt(0.101)
            critical = 50 * u / (np.hypot(1, 0.17 * 1.5) * (1 + 1.69 * u))
            trace = (critical / sigma) ** (0.5 + 1 / (1 + np.sqrt(1 / 600)))
        else:
            s = 0.04 / (1 + 0.0015 * np.log1p(3**1.7))
            critical = 20 * np.log1p((1 + s) * (1 / 15) ** (4 / 7)) ** (4 / 7) / np.sqrt(2)
            trace = 2 * critical / sigma
    out = HydrogenPartition("neutral", **opts)(gas)
    conserved(out)
    np.testing.assert_allclose(out["fHI"], trace * gas["neutral"], atol=0, rtol=2e-13)
    np.testing.assert_allclose(out["mHI"], trace * out["mNeutral"], atol=0, rtol=2e-13)


@pytest.mark.parametrize("model", ["gk11", "gd14", "polzin24"])
def test_full_neutral_reservoir_stays_physical_across_the_transition(model):
    rng = np.random.default_rng(812)
    gas = pynbody.new(gas=1024)
    gas["mass"].units = "Msol"
    gas["mass"][:] = 1
    gas["rho"] = SimArray((MP / 0.7) * 10 ** rng.uniform(-2, 8, len(gas)), "g cm^-3")
    gas["neutral"] = np.ones(len(gas))
    gas["Z"] = 0.0199 * 10 ** rng.uniform(-3, 0.5, len(gas))
    gas["U"] = 10 ** rng.uniform(-3, 3, len(gas))
    gas["column"] = SimArray(10 ** rng.uniform(12, 30, len(gas)), "cm^-2")
    opts = {"hydrogen_fraction": 0.7, "metallicity": "Z", "radiation": "U"}
    if model != "polzin24":
        opts["column"] = "column"
    if model == "gd14":
        opts["resolution"] = 100
    out = HydrogenPartition("neutral", molecular=model, **opts)(gas)
    conserved(out)
    np.testing.assert_array_equal(out["fNeutral"], 1)
    np.testing.assert_array_equal(out["fHI"] + out["fH2"], 1)


def test_independent_stored_rounding_tolerance_is_relative_to_neutral_hydrogen(gas):
    gas["neutral"][:] = [0.2, 0, 1e-18, 1]
    gas["rounded"] = np.asarray(gas["neutral"], dtype=np.float32)
    part = HydrogenPartition("neutral", hydrogen_fraction=0.7, molecular="stored", molecular_fraction="rounded")
    out = part(gas)
    conserved(out)
    np.testing.assert_allclose(out["fNeutral"], gas["neutral"], atol=0)
    assert (out["fHI"] >= 0).all()
    gas["rounded"][2] = 2e-18
    with pytest.raises(ValueError, match="neutral"):
        part(gas)


def test_masked_partition_preserves_undefined_and_trace_atomic_states(gas):
    table = ionization_table({"T": [1e4, 1e5]}, {"HI": [1, 1], "HII": [0, 0]}, source="example", equilibrium="CIE")
    ion = IonizationEquilibrium(0.7, table=table, bounds="nan")
    for part in (HydrogenPartition(ion), HydrogenPartition(ion, molecular="stored", molecular_fraction="molecular")):
        out = part(gas)
        for key in ("fHI", "fHII", "fH2", "mH2", "nH2", "XH2", "nNeutral"):
            assert np.isnan(out[key][-1])
    gas["atomic"] = np.full(4, 1e-25)
    atomic = HydrogenPartition(
        "atomic", neutral_basis="atomic", molecular="stored", molecular_fraction="molecular", hydrogen_fraction=0.7
    )(gas)
    np.testing.assert_allclose(atomic["fHI"], 1e-25, atol=0)


def test_input_abundances_are_detached(gas):
    gas["aH"] = np.full(4, 0.7)
    gas["molec"] = np.full(4, 0.2)
    gas["neut"] = np.full(4, 0.9)
    model = HydrogenPartition("neut", hydrogen_fraction="aH", molecular="stored", molecular_fraction="molec")
    out = model(gas)
    for key, field in (("XH", "aH"), ("fH2", "molec")):
        assert not np.shares_memory(out[key], gas[field])
    for option in [{"length": -1, "radiation": 1}, {"length": 1, "radiation": -1}]:
        with pytest.raises(ValueError):
            HydrogenPartition("neut", hydrogen_fraction=0.7, molecular="gk11", dust_ratio=1, **option)


def test_equivalent_metal_inputs_for_columns_spectra_and_transport(gas):
    gas["oxygen"] = gas["elements"][:, 2]
    ion = metal_model()
    option = {
        "element_field": "oxygen",
        "ion_fraction_field": ion.field("fOVI"),
        "atomic_mass": 15.999 * 1.66053906660e-24,
    }
    sky = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[-1, 1])
    phase = {"temperature_field": ion.field("temperature"), "temperature_cuts": [5e4]}
    direct = ColumnDensity(sky, ion.field("nOVI"), **phase)(gas)
    scaled = ColumnDensity(sky, **option, **phase)(gas)
    np.testing.assert_allclose(direct["phase_columns"], scaled["phase_columns"])
    edges = [-500, -2, 3, 500]
    segment = ([0, 0, 0], [2, 0, 0])
    ray = Sightline(*segment, velocity_edges=edges, **option)
    line = SightlineAbsorption(source=ray, rest_wavelength=1031.93, integrated_cross_section=1e-13)
    absorption = CalculatorBase.from_key(line.signature_key)(gas)
    col = Sightline(*segment, ion.field("nOVI"))(gas)["column_density"]
    np.testing.assert_allclose(np.dot(absorption["optical_depth"], np.diff(edges)), col * 1e-13, atol=0)
    for flow in (PlanarTransport, RadialTransport):
        masses = flow([0, 2], metal_mass_field=ion.field("mOVI"), **phase)(gas)
        fractions = flow([0, 2], metal_fraction_field=ion.field("XOVI"), **phase)(gas)
        weighted = flow([0, 2], mass_field=ion.field("mOVI"), **phase)(gas)
        np.testing.assert_allclose(masses["metal_mass_flux"], fractions["metal_mass_flux"])
        np.testing.assert_allclose(masses["metal_mass_flux"], weighted["mass_flux"])


def test_metal_budget_includes_unselected_species_and_excludes_helium(gas):
    table = ionization_table(
        {"log_T": [4, 6], "Z": [0, 3]},
        {"HeII": np.ones((2, 2)), "OVI": np.full((2, 2), 0.2), "CIV": np.full((2, 2), 0.5)},
        source="test composition",
        equilibrium="CIE",
    )
    g = gas[[1, 0, 0, 3]]
    composition = {"He": ("elements", 1), "C": ("elements", 3), "O": ("elements", 2)}
    model = IonizationEquilibrium(0.7, table=table, elements=composition, metallicity=0.02)
    out = model(g)
    np.testing.assert_allclose(out["XHeII"], 0.28)
    with pytest.raises(ValueError, match="metal budget"):
        IonizationEquilibrium(0.7, table=table, elements=composition, metallicity=0.019)(g)
    with pytest.raises(ValueError, match="metal budget"):
        IonizationEquilibrium(0.7, table=table, elements={"O": 1e-12}, metallicity=0)(g)
    with pytest.raises(ValueError, match="gas mass"):
        IonizationEquilibrium(0.7, table=table, elements={"He": 0.28}, metallicity=0.03)(g)
    primordial = IonizationEquilibrium(0.7, table=table, elements={"O": 0}, metallicity=0)(g)
    np.testing.assert_array_equal(primordial["nOVI"], 0)


def test_shared_sources_once_and_masked_results_do_not_enter_finite_budgets(gas, monkeypatch):
    calls = []
    original = IonizationEquilibrium.calculate

    def recorded(self, sim, params=None):
        calls.append(len(sim.gas))
        return original(self, sim, params)

    monkeypatch.setattr(IonizationEquilibrium, "calculate", recorded)
    model = metal_model()
    pipeline = Pipeline(
        {"ions": model, "o": model.field("mOVI"), "c": model.field("nCIV"), "total": SpeciesBudget(model)}
    )
    out = pipeline(gas)
    np.testing.assert_allclose(out["ions"]["mOVI"], out["o"])
    assert calls == [len(gas)]
    gas["temp"][0] = 100
    masked = IonizationEquilibrium(0.7, table=model.table, elements={"O": 0.012}, bounds="nan")
    np.testing.assert_array_equal(masked.field("valid")(gas), [False, True, True, True])
    with pytest.raises(ValueError, match="finite"):
        SpeciesBudget(masked)(gas)
    with pytest.raises(ValueError, match="finite"):
        RadialTransport([0, 2], mass_field=masked.field("mOVI"))(gas)


def test_custom_ionizing_rate_and_conversion_context(gas):
    gas.properties["a"] = 0.5
    gas.properties["h"] = 0.7
    expected = IonizationEquilibrium(0.7, background="HM12", shielding="rahmati13")(gas)
    cross = 2.62e-18
    gas["custom_rate"] = SimArray(np.full(4, 3.42e-13 * units.yr.in_units("s")), "yr^-1")
    gas["rho"].convert_units("Msol kpc^-3 a^-3 h^2")
    np.testing.assert_allclose(gas["rho"].in_units("g cm^-3"), MP / 0.7 * np.array([1e-4, 1e-2, 1, 100]), atol=0)
    out = IonizationEquilibrium(0.7, photo_rate="custom_rate", cross_section=cross, shielding="rahmati13")(gas)
    for key in ("nH", "fHI", "photo_rate"):
        np.testing.assert_allclose(out[key], expected[key], atol=0, rtol=1e-12)
    with pytest.raises(ValueError, match="redshift"):
        IonizationEquilibrium(0.7, background="HM01", shielding="rahmati13_z0")(gas)
    with pytest.raises(ValueError):
        IonizationEquilibrium(0.7, cross_section=1e-18, photo_rate=0)


def test_stored_partition_rejects_impossible_columns_and_does_not_hide_units(gas):
    gas["Nbad"] = SimArray(np.ones(4), "cm^-3")
    invalid = HydrogenPartition(
        "neutral", hydrogen_fraction=0.7, molecular="gk11", column="Nbad", metallicity=0.01, radiation=1
    )
    with pytest.raises(units.UnitsException):
        invalid(gas)
    with pytest.raises(ValueError, match="Atomic"):
        HydrogenPartition(
            "neutral", hydrogen_fraction=0.7, neutral_basis="atomic", molecular="stored", molecular_fraction="molecular"
        )(gas)
    with pytest.raises(ValueError, match="mass_field"):
        SpeciesBudget(IonizationEquilibrium(0.7, mass_field=None))
    np.testing.assert_array_equal(SpeciesBudget(metal_model())(pynbody.new(dm=2))["mOVI"], 0)


@pytest.mark.parametrize("options", [{"molecular": "gk11", "length": 50}, {"molecular": "polzin24"}])
def test_molecular_model_uses_the_same_gas_mass_budget_for_stored_and_computed_hydrogen(gas, options):
    gas["excessZ"] = SimArray([0, 0.001, 0.3, 0.301], "1")
    for model in (
        HydrogenPartition("neutral", hydrogen_fraction=0.7, radiation=1, metallicity="excessZ", **options),
        HydrogenPartition(IonizationEquilibrium(0.7), radiation=1, metallicity="excessZ", **options),
    ):
        conserved(model(gas[:3]))
        with pytest.raises(ValueError, match="gas mass"):
            model(gas)
