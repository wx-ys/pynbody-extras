"""Independent definitions and executable examples for non-column bin registrations.

The catalogue builder prefers an operation's documented API when available.
These records explain query syntax, deferred recipes and registration-only names.
Only the tests execute the example strings.
"""

from __future__ import annotations

# Select one representative scalar from each factory. All plans are constructed
# without executing the particle kernels. A passing geometry check is necessary
# but cannot prove that a future snapshot has the required fields.
_SHELLS = 'Bin1D("r", edges=[0, 1, 2], include_rightmost=False)'
_RINGS = 'Bin1D("rxy", edges=[0, 1, 2])'
_PLANE = 'Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1, 2])'

_FACTORIES = {
    "abundance": (
        _SHELLS,
        '("O", "Fe").number_ratio',
        "In r or rxy bins, the number ratio is sum(w X)/sum(w Y) times A_Y/A_X for element "
        "mass fractions X and Y and atomic masses A. Default weights are particle masses. "
        "A zero denominator gives NaN. Supply a solar number ratio for relative abundance in dex.",
    ),
    "cgm": (
        _SHELLS,
        "(temperature_cuts=(1e5,)).phases[1].mass_fraction",
        "On continuous half-open spherical shells, cuts in K divide gas into ordered phases "
        "with equality assigned to the hotter phase. Each mass fraction divides a phase's mass "
        "by the total gas mass of its own shell. Volume fractions instead use sums of mass/rho.",
    ),
    "column_density": (
        _PLANE,
        '("nHI").column_density',
        "On two Cartesian axes sum species number density times gas volume over the chosen "
        "line of sight and divide by pixel area for a column in cm^-2. Alternatively supply "
        "an element mass fraction, atomic mass in grams and optionally an ion fraction. "
        "No ionization balance is solved.",
    ),
    "deposit": (
        _PLANE,
        '("mass", method="cic").values',
        "NGP assigns each particle to a cell. CIC distributes to adjacent centres. Normalized "
        "SPH uses centres within twice the smoothing length and falls back to CIC for unresolved "
        "kernels. With assignment coefficients a, values are sum(a x) or sum(a w x)/sum(a w) "
        "when weight_field is set. Enable periodic wrapping only on a complete periodic domain.",
    ),
    "equilibrium": (
        _SHELLS,
        "(cosmic_baryon_fraction=0.16).hydrostatic_mass",
        "Use continuous half-open r shells and all gravitating families. At each midpoint "
        "M_HSE = -r² (dP/dr)/(G rho_gas), using volume-averaged pressure and gas mass divided "
        "by gas volume. The gradient requires adjacent populated shells. Baryon retention "
        "divides the enclosed gas-plus-stellar fraction by the cosmic baryon fraction.",
    ),
    "extrema": (
        _PLANE,
        '("mass", mode="max").value',
        "For each cell choose the first input member attaining the minimum or maximum finite "
        "field value. The value retains field units. Check valid and tie_count before using "
        "the view-relative index. Empty cells have index -1 and zero as the particle ID placeholder.",
    ),
    "fourier": (
        _RINGS,
        "(m=4, min_particles=20).amplitude",
        "In a centred face-on rxy ring use C_m = sum(M exp(-i m phi))/sum(M). The amplitude "
        "is |C_m| and for positive m the orientation is -arg(C_m)/m in radians. Only positive "
        "masses off the axis count toward min_particles. Speeds require rest-frame velocities. "
        "The inertia-tensor speed always uses the quadrupole.",
    ),
    "free_fall": (
        _SHELLS,
        '(definition="local").free_fall_time',
        "On continuous half-open r shells use all gravitating mass inside the arithmetic midpoint r, "
        "including the unbinned core. The default strict boundary excludes equality. With enclosed "
        "mass M, t_ff² equals pi² r³/(8 G M) for mean_density or 2 r³/(G M) for local. "
        "Cooling ratios require gas cooling data.",
    ),
    "gas_projection": (
        _PLANE,
        "().compton_y",
        "For optically thin gas on a Cartesian plane, thermal SZ y = sigma_T sum(n_e k_B T V) "
        "/ (m_e c² A), with particle volumes V = mass/rho and pixel area A. This is dimensionless. "
        "Source-frame X-ray maps require an emissivity or band coefficient field.",
    ),
    "jeans": (
        _SHELLS,
        "().jeans_mass",
        "For each gas element lambda_J = c_eff sqrt(pi/(G rho)) and M_J = pi rho lambda_J³/6. "
        "Mass-weight the local scales in r or rxy bins. Use positive density and a sound speed. "
        "An optional 3D random velocity dispersion contributes dispersion²/3 to c_eff².",
    ),
    "kinematics": (
        _PLANE,
        '(weight_field="mass").dispersion',
        "The omitted Cartesian axis sets the line of sight. For velocities v relative to the "
        "systemic velocity, V = sum(w v)/sum(w) and sigma² = sum(w (v - V)²)/sum(w). "
        "The RMS speed is sqrt(V² + sigma²). Choose the tracer weights and reference frame "
        "before interpreting the km/s maps.",
    ),
    "lensing": (
        _RINGS,
        "(sigma_crit=1e9).tangential_shear",
        "For contiguous rxy annuli use physical Msol/kpc². At outer radius R, "
        "gamma_t = (M_enclosed/(pi R²) - Sigma_annulus)/Sigma_crit, including the core "
        "below the first bin. A constant background cancels in shear but shifts convergence "
        "to (Sigma_annulus - background)/Sigma_crit.",
    ),
    "photometry": (
        _RINGS,
        '("g", "r").color["g", "r"]',
        "In a stellar r or rxy bin add fluxes before taking magnitudes. Linear inputs give "
        "m = zero_point - 2.5 log10(sum(flux)). With magnitudes=True, add relative fluxes "
        "10^(-0.4 m_i). Consecutive colours subtract the second integrated magnitude from the first.",
    ),
    "rotation_curve": (
        _RINGS,
        '(method="spherical").v_circ',
        "At r or rxy bin centres the spherical model uses v_c² = G M(<R)/R from all selected "
        "mass, including the unbinned interior. Midplane gravity instead uses signed radial "
        "acceleration at four azimuths with optional Plummer softening. The enclosed_mass "
        "column remains spherical for either model.",
    ),
    "spectroscopy": (
        _PLANE,
        "(min_temperature=1e6).spectroscopic_temperature",
        "For gas in [min_temperature, max_temperature) K, average temperature with weights "
        "n_e² V (k_B T)^(-3/4) using k_B T in keV. The projected velocity moments use "
        "emission measure n_e n_H V unless an X-ray band is supplied, in which case "
        "they use band luminosity.",
    ),
    "spin": (
        _SHELLS,
        "(reference=(0, 0, 1)).angular_momentum_z",
        "On centred r or rxy shells in the rest frame, J = sum(m r cross v). Specific angular "
        "momentum divides J by the shell mass. The angle in degrees compares J with the reference "
        "direction. Retrograde mass has negative projected angular momentum along that reference.",
    ),
    "star_formation": (
        _PLANE,
        '(window="100 Myr", now=5.0).sfr_surface_density',
        "Sum birth masses for nonnegative formation times in the recent closed interval and "
        "divide by the full window and projected bin area for Msol yr^-1 kpc^-2. Bare times "
        "use Gyr. Instantaneous gas rates require a separate gas_sfr_field. The depletion time "
        "divides gas mass by the chosen rate.",
    ),
}


def _factory_sections(name: str) -> tuple[str, str]:
    grid, select, notes = _FACTORIES[name]
    example = (
        "Build a deferred field. Call plan(sim) after checking the selection, units and input fields.\n\n"
        ">>> from pynbodyext.calculate import Bin1D\n"
        f">>> grid = {grid}\n"
        f">>> key = grid.queries.{name}{select}\n"
        ">>> plan = grid[key]\n"
        '>>> assert grid.queries.describe(key)["available"] and callable(plan)'
    )
    return notes, example


_PARTICLES = """\
>>> import numpy as np
>>> import pynbody
>>> from pynbody.array import SimArray
>>> from pynbodyext.calculate import Bin1D
>>> sim = pynbody.new(star=2)
>>> sim["pos"] = SimArray([[0.2, 0, 0], [0.4, 0, 0]], "kpc")
>>> sim["mass"] = SimArray([1., 3.], "Msol")
"""
_BIN = '>>> grid = Bin1D("x", edges=[0, 1])(sim)\n'

# Hand-computed answers use x = [1, 3], with weights [1, 3] where supported.
_STATS = {
    "disp": ("sqrt(sum(w (x - mu)²)/sum(w)) about the weighted mean mu, in field units", "np.sqrt(0.75)"),
    "icdf50": (
        "the smallest sorted value reaching half the cumulative weight, without interpolation, in field units",
        "3",
    ),
    "max": ("the largest finite value in field units", "3"),
    "mean": ("sum(w x)/sum(w) in field units", "2.5"),
    "median": (
        "the 50th percentile by linear interpolation at sorted cumulative weights after subtracting "
        "the first weight from both the cumulative and total weights, in field units",
        "2",
    ),
    "min": ("the smallest finite value in field units", "1"),
    "p16": (
        "the 16th percentile in field units by linear interpolation between sorted values "
        "at coordinates (cumulative_weight - first_weight)/(total_weight - first_weight)",
        "1.32",
    ),
    "rms": ("sqrt(sum(w x²)/sum(w)) about zero in field units", "np.sqrt(7)"),
    "skewness": (
        "the dimensionless weighted mean of ((x - mu)/sigma)³ using the population mean and "
        "standard deviation, undefined for zero spread",
        "-2 / np.sqrt(3)",
    ),
    "sum": ("sum(w x) in the product of weight and field units, or sum(x) in field units without weights", "10"),
    "variance": ("sum(w (x - mu)²)/sum(w) about the weighted mean mu in squared field units", "0.75"),
}

_TRANSFORMS = {
    "abs": ("|x|, preserving units and discarding sign", "[-1., 3.]", "2"),
    "log": ("ln(x) with dimensionless output", "[1., np.e]", "0.5"),
    "log10": ("log base 10 of x with dimensionless output", "[1., 100.]", "1"),
    "sqrt": ("sqrt(x) for nonnegative x with square-root units", "[1., 9.]", "2"),
    "square": ("x² in squared field units", "[1., 3.]", "5"),
}


def _statistic(name: str) -> tuple[str, str]:
    definition, answer = _STATS[name]
    notes = "For each particle bin return " + definition + ". "
    weight = "@mass"
    if name in ("min", "max"):
        weight = ""
        notes += "Explicit weights are unsupported. Empty support gives NaN."
    elif name == "sum":
        notes += "Signed weights are allowed. No division by total weight is applied."
    else:
        notes += "Weights default to one. Exclude nonfinite pairs and zero weights. Negative weights are invalid. Empty support gives NaN."
    return notes, (
        _PARTICLES.replace("star=2", "gas=2")
        + '>>> sim["temp"] = SimArray([1., 3.], "K")\n'
        + _BIN
        + f'>>> np.testing.assert_allclose(grid["temp.{name}{weight}"], [{answer}])'
    )


def _transform(name: str) -> tuple[str, str]:
    definition, values, answer = _TRANSFORMS[name]
    notes = f"Apply {definition} to each particle before reduction. Chained transforms run left to right."
    if name in ("log", "log10"):
        notes += " Supply positive values in a fixed reference unit. Normalize dimensional quantities before logging."
    return notes, (
        _PARTICLES
        + f'>>> sim["signal"] = SimArray({values}, "1")\n'
        + _BIN
        + f'>>> np.testing.assert_allclose(grid["signal.{name}.mean"], [{answer}])'
    )


_AXIS = ">>> import numpy as np\n>>> from pynbodyext.calculate import BinAxis\n"
_AXES = {
    "algorithms": (
        "Linear spacing divides [min, max] into equal widths. Log spacing uses a constant ratio "
        "and requires positive bounds. Equaln and quantile use quantiles of finite in-range samples "
        "with the requested endpoints. Ties can prevent strictly increasing edges.",
        _PARTICLES + '>>> grid = Bin1D("x", 0.1, 10, 2, mode="log")(sim)\n'
        ">>> np.testing.assert_allclose(grid.edges, [0.1, 1, 10])",
    ),
    "measure_types": (
        "For bounds a and b the linear width is b-a, annulus area is pi (b²-a²), and shell volume "
        "is 4 pi (b³-a³)/3. Overriding a live grid's measure type changes density normalization "
        "without moving the particles. Pass None to restore the default.",
        _PARTICLES + '>>> grid = Bin1D("rxy", edges=[0, 2])(sim)\n'
        '>>> np.testing.assert_allclose(grid["measure"], [4*np.pi])\n'
        '>>> grid.axes.set_measure_type("rxy", "linear")\n'
        '>>> np.testing.assert_allclose(grid["measure"], [2])',
    ),
    "measures": (
        "An axis resolves registered overrides by alias, then field name. With no override, "
        "rxy and R use annular area, r uses spherical shell volume, and other axes use width. "
        "Grid density divides by the product of effective axis measures.",
        _AXIS + '>>> a = BinAxis("r", "r", np.array([1.]), np.array([2.]))\n'
        ">>> np.testing.assert_allclose(a.measure, [4*np.pi*(8-1)/3])",
    ),
    "properties": (
        "Lower and upper bounds a, b yield the arithmetic centre (a+b)/2 and width b-a in "
        "coordinate units even for logarithmic spacing. Gaps between bins do not add width.",
        _AXIS + '>>> a = BinAxis("x", "x", np.array([0., 3.]), np.array([1., 5.]))\n'
        ">>> np.testing.assert_allclose(a.centers, [0.5, 4])\n"
        ">>> np.testing.assert_allclose(a.widths, [1, 2])",
    ),
}

_PARSE = '>>> from pynbodyext.calculate import Bin1D\n>>> axis = Bin1D("x", edges=[0, 1])\n'
_SYNTAX = {
    "density": (
        "Bare density divides mass.sum by bin measure. A field with the density suffix takes "
        "its transformed sum per measure. count.density measures number per measure. Check "
        "whether the grid represents lengths, projected areas or physical volumes.",
        _PARTICLES + _BIN + '>>> np.testing.assert_allclose(grid["mass.sum.density"].in_units("Msol kpc^-1"), [4])',
    ),
    "examples": (
        "Describe a query to inspect parsed components without evaluating particle fields. "
        "The geometry check cannot establish field availability. Dots after @ belong to the weight name.",
        _PARSE + '>>> info = axis.queries.describe("v.mean@w.density")\n>>> assert info["weight"] == "w.density"',
    ),
    "pipeline": (
        "In field.transform.statistic@weight, apply every transform to the field in order, "
        "then reduce within each bin using the unchanged weight column. For literal dotted field names "
        "use the measured grid's stat method.",
        _PARSE + '>>> info = axis.queries.describe("v.abs.mean@mass")\n'
        '>>> assert info["transforms"] == ["abs"] and info["weight"] == "mass"',
    ),
    "statistics": (
        "Statistic names match without case sensitivity. Decimal levels pQ and icdfQ accept "
        "0 <= Q <= 100. The former interpolates with legacy coordinates and the latter selects "
        "the lower inverse cumulative distribution.",
        _PARSE + '>>> info = axis.queries.describe("v.abs.icdf84.5@mass")\n'
        '>>> assert info["method"] == "inverted_cdf" and info["percentile"] == 84.5',
    ),
}

_IMAGE = """\
>>> import numpy as np
>>> from pynbodyext.imaging.image.data import ImageData
>>> image = ImageData(np.array([[1., 2.], [3., 4.]]))
"""
_VIEWS = {
    "display": (
        "Display maps numerical pixels to RGBA in (row y, column x, channel) order. "
        "Colour limits and stretches affect appearance only. Use the original pixels for measurements.",
        _IMAGE + '>>> rgba = image.display.to_rgba(cmap="viridis")\n>>> assert rgba.shape == (2, 2, 4)',
    ),
    "post": (
        "The calculation package installs a view for applying registered image operations. "
        "For Gini sort n absolute pixel fluxes f_i with one-based ranks and compute "
        "sum((2i-n-1) f_i)/((n-1) sum(f_i)). Require at least two valid pixels and nonzero flux.",
        ">>> import pynbodyext.calculate\n" + _IMAGE + ">>> np.testing.assert_allclose(image.post.gini(), 1/3)",
    ),
    "process": (
        "The processing view works on measured image values. For example, the morphology view "
        "uses selected finite pixels to measure flux concentration. For surface brightness enable "
        "area weighting to convert pixels to fluxes before taking the Gini coefficient.",
        _IMAGE + ">>> np.testing.assert_allclose(image.process.morphology.gini(), 1/3)",
    ),
}


_GRID = """\
>>> from pynbodyext.calculate import Bin1D
>>> x, y, z = (Bin1D(k, edges=[0, 1, 2]) for k in "xyz")
"""
_VIEW = (
    _GRID
    + """\
>>> from pynbodyext import viz
>>> volume = (x @ y @ z)["mass.sum.density"].volume
>>> camera = viz.Camera([1, 1, 1], [0, 0, 1], 2, 2, (2, 2))
>>> observation = viz.view(camera).integral(name="column")(volume)
"""
)
_MESH = """\
>>> from pynbodyext import viz
>>> from pynbodyext.properties import VoronoiMeasurement
>>> mesh = VoronoiMeasurement(fields=("rho", "temp"))
"""

# These operation names identify adapters in serialized plans. Expose the public
# syntax to create them instead of importing private observation postprocessors.
_POSTS = {
    "value.as_image": (
        "A two-axis scalar field uses (first axis, second axis) storage. The image adapter "
        "transposes to (row, column), keeping the first coordinate horizontal and retaining "
        "physical edges and units. No line-of-sight projection is applied here.",
        _GRID + '>>> plan = (x @ y)["mass.sum"].image',
    ),
    "value.as_profile": (
        "Select named columns and detach their ordered one-dimensional bin geometry. The profile "
        "retains units and values without the live particle membership. Include every column "
        "needed by subsequent profile operations before saving.",
        _GRID + '>>> plan = x.profile.select("count", "mass.sum")',
    ),
    "value.bin_columns": (
        "Select a subset of versioned column requests on a grid and store them as SavedBins. "
        "Selection retains grid dimensions, geometry and measured units. New particle-dependent "
        "columns require a live grid with its original selection and frame.",
        _GRID + '>>> plan = (x @ y).select("count", "mass.sum")',
    ),
    "value.as_volume": (
        "Legacy volume binding reorders a Cartesian scalar field into physical xyz order, under "
        "the key values. This operation neither projects nor divides by cell volume. Use the "
        "field job's volume property for new volume recipes.",
        _GRID + ">>> from pynbodyext.calculate.bins.volumes import AsVolume\n"
        '>>> plan = AsVolume()((x @ y @ z)["mass.sum"])',
    ),
    "value.volume_plan": (
        "Bind contiguous Cartesian x, y and z axes to an xyz volume recipe. The scalar values "
        "retain the measured field units. For a density field divide summed mass by cell volume "
        "in the bin query before sampling or projecting.",
        _GRID + '>>> plan = (x @ y @ z)["mass.sum.density"].volume',
    ),
    "value.observe": (
        "A view binds the camera and requested scalar maps or rendered bands to a physical volume. "
        "An integral map sums field times ray segment length. For density in Msol/kpc³ and "
        "path lengths in kpc its units are Msol/kpc². The result retains the camera and named outputs.",
        _VIEW + ">>> plan = observation",
    ),
    "value.observation_image": (
        "Select one requested scalar projection by name or use band(name) for a rendered linear "
        "band. Both expose detector images in (row y, column x) order. Select the scientific "
        "output before applying a display stretch.",
        _VIEW + '>>> plan = observation.image("column")',
    ),
    "value.voronoi_resample": (
        "Resample a site field to a Cartesian grid using natural neighbours or DTFE at cell "
        "centres. Passing mass instead of field converts site masses to density in Msol/kpc³ "
        "with conservative deposition over the complete domain by default. Ordinary scalar "
        "interpolation preserves field units without enforcing mass conservation.",
        _MESH + '>>> plan = viz.resample(mesh, method="dtfe", field="rho", resolution=16)',
    ),
    "value.voronoi_resample_fields": (
        "Sample multiple named fields on one xyz grid. Scalar channels use cell-centre "
        "interpolation. Channels in masses are densities, normalized per source over the entire "
        "domain by default. Verify sum(rho times cell volume) against total mass for each "
        "conservative channel.",
        _MESH + '>>> plan = viz.resample(mesh, method="dtfe", fields=("rho", "temp"), resolution=16)',
    ),
}


def operation_sections(group: str, name: str, metadata: object) -> dict[str, str]:
    """Return only reviewed definitions for registrations lacking a documented API."""
    if group == "query_factories" and name not in _FACTORIES:
        notes = "Check the factory signature and available parameters before requesting columns on a particular geometry."
        example = (
            f"Inspect the available settings before calling plan.queries.{name}(...).\n\n"
            ">>> from pynbodyext.calculate import Bin1D\n"
            f">>> factory = Bin1D('x').queries.{name}\n"
            ">>> assert callable(factory)"
        )
    elif group == "posts" and name not in _POSTS:
        notes = "Check the declared operation and version before binding a compatible calculator or applying a measured value."
        example = (
            ">>> from pynbodyext.calculate import Post\n"
            f">>> operation = Post.qualified()[{name!r}]\n"
            f">>> assert operation.operation_id == {name!r}"
        )
    elif group == "query_factories":
        notes, example = _factory_sections(name)
    elif group == "posts":
        notes, code = _POSTS[name]
        example = (
            f"Bind the operation without running its data source.\n\n{code}\n>>> assert plan.operation == {name!r}"
        )
    elif group == "statistics":
        notes, example = _statistic(name)
    elif group == "transforms":
        notes, example = _transform(name)
    else:
        notes, example = {"axes": _AXES, "syntax": _SYNTAX, "image_views": _VIEWS}[group][name]
    return {"Notes": notes, "Examples": example}
