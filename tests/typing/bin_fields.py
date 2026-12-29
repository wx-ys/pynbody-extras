from typing import assert_type

from pynbodyext.calculate import PSF, Bin1D, Bin2D, Bin3D, Field1D, Field2D, Field3D, FitResult, Gini, PeakBarResult


def check_measurement_imports() -> None:
    from pynbodyext.extensions.properties.inertia import InertiaTensor as ConcreteTensor
    from pynbodyext.properties import InertiaTensor

    assert_type(ConcreteTensor(), InertiaTensor)
    assert_type(InertiaTensor(), ConcreteTensor)


def check(sim: object) -> None:
    from pynbodyext.calculate import BoundPost, ImagePlan, VolumeData, VolumePlan, per_bin
    from pynbodyext.properties import ParamSum

    x = Bin1D("x", 0, 2, 2)
    y = Bin1D("y", 0, 2, 2)
    z = Bin1D("z", 0, 2, 2)
    rings = Bin1D("rxy", 0, "10 kpc", 40)
    xy = x @ y
    total = ParamSum("mass")
    assert_type(x[total](sim), Field1D)
    assert_type(xy[per_bin(total, unit="Msol")](sim), Field2D)
    assert_type(x.select(total=total)(sim)["total"], Field1D)
    assert_type(rings(sim).query("count", "mass.mean"), dict[str, Field1D])
    assert_type(xy(sim).query("mass.sum")["mass.sum"], Field2D)
    assert_type(xy(sim).stat("mass", "mean"), Field2D)
    assert_type(xy(sim).queries.explicit("mass", "mean"), Field2D)
    assert_type((xy @ z)(sim).stat["mass.sum"], Field3D)
    assert_type(rings(sim).star["A2"], Field1D)
    assert_type(rings(sim).star.profile.bar(), PeakBarResult)
    assert_type(rings.profile.bar()(sim), PeakBarResult)
    assert_type(rings.profile.bar()(sim).method, str)
    assert_type(rings(sim)[rings.queries.fourier(m=4).amplitude], Field1D)
    assert_type(xy(sim).as_2d()["count"], Field2D)
    assert_type(rings["mass.sum"].profile.fit()(sim), FitResult)
    assert_type(rings(sim)["mass.sum"].profile.fit(), FitResult)
    assert_type(xy(sim)["mass.sum"].in_units("kg"), Field2D)
    assert_type(xy["mass.sum"].image.gini()(sim), float)
    assert_type(Gini()(PSF(fwhm=0.5)(xy["mass.sum"].image))(sim), float)
    assert_type((x @ y @ z)(sim)["mass.sum"], Field3D)
    assert_type((x @ (y @ z))(sim)["mass.sum"], Field3D)
    assert_type(Bin2D(x, y).with_active(["count"])(sim)["count"], Field2D)
    assert_type(Bin3D(x, y, z)(sim)["mass.sum"], Field3D)
    cube = x @ y @ z
    volume: BoundPost[VolumeData] = cube["mass.sum"].volume
    assert_type(volume(sim), VolumeData)
    assert_type(cube["mass.sum"].volume, VolumePlan)
    assert_type(cube["mass.sum"].volume.smooth("200 pc").gradient("z"), VolumePlan)
    assert_type(cube["mass.sum"].volume.slice("x", 0), ImagePlan)
    assert_type(cube["mass.sum"].volume(sim), VolumeData)
    assert_type(cube(sim)["mass.sum"].volume.with_field("count", cube(sim)["count"]), VolumeData)
    # These unsupported attributes must still produce the indicated mypy errors.
    _ = xy["mass.sum"].volume  # type: ignore[misc]
    _ = xy(sim)["mass.sum"].volume  # type: ignore[attr-defined]
    _ = xy(sim).profile  # type: ignore[misc]
    _ = rings(sim)["A2"].image  # type: ignore[attr-defined]
    _ = xy(sim)["mass.sum"].profile  # type: ignore[attr-defined]
    _ = (x @ y @ z)(sim)["mass.sum"].image  # type: ignore[attr-defined]
    xy["mass.sum"].image.gini().psf(fwhm=1)  # type: ignore[attr-defined]
    rings(sim)["A2"].profile.bar()  # type: ignore[attr-defined]
    Gini()(x)  # type: ignore[arg-type]


def migrated(sim: object) -> None:
    from pynbodyext.calculate import AbundanceGradientResult, KinematicsResult, SavedBins

    rings = Bin1D("rxy", edges=[0.0, 1.0, 2.0])
    xy = Bin1D("x", 0, 1, 2) @ Bin1D("y", 0, 1, 2)
    sphere = Bin1D("r", edges=[0.0, 1.0, 2.0], include_rightmost=False)
    abundance = rings.queries.abundance("O", "H")
    assert_type(rings[abundance.log_abundance].profile.abundance_gradient()(sim), AbundanceGradientResult)
    assert_type(rings(sim)[abundance.log_abundance].profile.abundance_gradient(), AbundanceGradientResult)
    assert_type(rings(sim)[rings.queries.spin().angle_deg], Field1D)
    assert_type(xy.kinematics(psf=[[1.0]])(sim), KinematicsResult)
    assert_type(xy(sim).kinematics(apertures=(0.5,)), KinematicsResult)
    k = xy.queries.kinematics(weight_field="mass")
    assert_type(xy(sim)[k.velocity], Field2D)
    assert_type(xy.select(*k.required)(sim), SavedBins[Field2D])
    assert_type(xy.select(*k.required)(sim).kinematics(), KinematicsResult)
    assert_type(xy(sim)[xy.queries.column_density("nH").column_density], Field2D)
    assert_type(xy[xy.queries.gas_projection().compton_y].image.gini()(sim), float)
    assert_type(xy(sim)[xy.queries.spectroscopy(min_temperature="1e6 K").dispersion], Field2D)
    assert_type(xy(sim)[xy.queries.star_formation().sfr], Field2D)
    assert_type(rings(sim)[rings.queries.lensing("1 Msol kpc^-2").kappa], Field1D)
    assert_type(rings(sim)[rings.queries.photometry("B", "V").color["B", "V"]], Field1D)
    assert_type(sphere(sim)[sphere.queries.free_fall().free_fall_time], Field1D)
    cgm = sphere.queries.cgm(temperature_cuts=(1e5,))
    assert_type(sphere(sim)[cgm.phases[1].mass], Field1D)
    halo = sphere.queries.equilibrium(cosmic_baryon_fraction=0.16)
    assert_type(sphere(sim)[halo.pressure_support], Field1D)
    assert_type(sphere(sim)[sphere.queries.jeans().jeans_length], Field1D)
    assert_type(xy(sim)[xy.queries.extrema("rho").id], Field2D)
    assert_type(xy(sim)[xy.queries.deposit().density], Field2D)
    rings.kinematics()  # type: ignore[attr-defined]
    rings(sim).kinematics()  # type: ignore[misc]
    rings["count"].covering_fraction(1, [0, 1])  # type: ignore[attr-defined]
    xy.queries.kinematics(systemic_velocity=object())  # type: ignore[arg-type]
    xy.queries.spectroscopy()  # type: ignore[call-arg]


def products(sim: object) -> None:
    from typing import Any

    from pynbody.array import SimArray

    from pynbodyext.calculate import BoundPost, ImagePlan
    from pynbodyext.properties import GasProjection, PPVCube, XRayBands

    x = Bin1D("x", 0, 1, 3)
    xy = x @ Bin1D("y", 0, 1, 5)
    assert_type(xy.conditional("x")(sim), dict[str, Any])
    assert_type(xy(sim).conditional("y"), dict[str, Any])
    assert_type(xy["mass.sum"].image.isophote(0.1)(sim), dict[str, Any])
    assert_type(xy(sim)["mass.sum"].image.isophote(0.1), dict[str, Any])

    def projections(cube: PPVCube, gas: GasProjection, bands: XRayBands) -> None:
        assert_type(cube.spectrum(), BoundPost[SimArray])
        assert_type(cube.position_velocity("y"), BoundPost[SimArray])
        assert_type(gas.image("compton_y"), ImagePlan)
        assert_type(bands.image("soft").gini()(sim), float)
        _ = cube.spectrum().image  # type: ignore[attr-defined]
        _ = bands.image("soft").profile  # type: ignore[attr-defined]


def post_inputs(sim: object) -> None:
    import numpy as np

    from pynbodyext.calculate import BoundPost, FitIsophotes, ImageClumps, ImagePlan, Kinemetry, ProfileData
    from pynbodyext.imaging.image import Isophote, IsophoteList, KinemetryProfile, KinemetryRing
    from pynbodyext.imaging.photometry import PhotometricFit

    rings = Bin1D("rxy", edges=[0, 1, 2])
    q = rings.queries.fourier(m=2, min_particles=3)
    assert_type(rings.profile.select("count", q.amplitude)(sim), ProfileData)
    assert_type(rings(sim).profile.select(q.amplitude), ProfileData)

    xy = Bin1D("x", 0, 4, 4) @ Bin1D("y", 0, 2, 2)
    image = xy["mass.sum"].image
    assert_type(image.psf(fwhm="500 pc"), ImagePlan)
    assert_type(image.decompose("disk", kind="mass"), BoundPost[PhotometricFit])
    assert_type(image.decompose()(sim), PhotometricFit)
    assert_type(ImageClumps("1 Msol")(image), BoundPost[dict[str, np.ndarray]])
    assert_type(ImageClumps("1 Msol").apply(image(sim)), dict[str, np.ndarray])
    assert_type(image(sim).clumps("1 Msol"), dict[str, np.ndarray])
    assert_type(image.fit_isophotes([0.5, 1.0]), BoundPost[IsophoteList])
    assert_type(image.fit_isophotes(threads=2), BoundPost[IsophoteList])
    assert_type(FitIsophotes(threads=1).apply(image(sim)), IsophoteList)
    assert_type(image(sim).fit_isophotes(threads=0), IsophoteList)
    assert_type(FitIsophotes(0.5)(image)(sim), IsophoteList)
    profile = image(sim).fit_isophotes(sma=0.5)
    assert_type(profile, IsophoteList)
    assert_type(profile[0], Isophote)
    assert_type(profile[0].a_4_err, float)
    assert_type(profile[profile.valid], IsophoteList)
    assert_type(image.kinemetry([0.5, 1.0]), BoundPost[KinemetryProfile])
    assert_type(Kinemetry(0.5)(image)(sim), KinemetryProfile)
    velocity_profile = image(sim).kinemetry(sma=0.5)
    assert_type(velocity_profile, KinemetryProfile)
    assert_type(velocity_profile[0], KinemetryRing)
    assert_type(velocity_profile[velocity_profile.valid], KinemetryProfile)
    ImageClumps("1 Msol")(rings["mass.sum"].profile)  # type: ignore[arg-type]
    rings.profile.select(123)  # type: ignore[arg-type]
