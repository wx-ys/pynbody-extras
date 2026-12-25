"""Physical conventions and worked live-grid selections for built-in derived columns.

Use the public query factories for parameterized or hidden keys. Each factory
group shares its example setup and conventions. Keep the expression for the
measured column alongside its own definition so the test can check its identity.
"""

from __future__ import annotations

from typing import NamedTuple


class _Column(NamedTuple):
    notes: str
    axis: str
    sample: str
    inputs: str
    expression: str


_COLUMNS: dict[str, _Column] = {}


def _group(
    axis: str,
    sample: str,
    inputs: str,
    common: str,
    fields: dict[str, str | tuple[str, str]],
    *,
    prefix: str = "",
    factory: str = "",
) -> None:
    """Bind public factory attributes to their registered field names."""
    for suffix, spec in fields.items():
        attribute, text = (suffix, spec) if isinstance(spec, str) else spec
        name = prefix + suffix
        if name in _COLUMNS:
            raise ValueError(f"Duplicate derived documentation for {name}")
        expr = f"grid.queries.{factory}.{attribute}" if factory else repr(name)
        _COLUMNS[name] = _Column(f"{text} {common}".strip(), axis, sample, inputs, expr)


_group(
    "r",
    "sim",
    "particle masses and gas among the selected families",
    "Use the live grid's membership and effective axis measures.",
    {
        "measure": "Multiply the per-axis measures. For radial edges a and b the defaults are 4π(b³−a³)/3 on r shells and π(b²−a²) on rxy rings.",
        "count": "Sum one per assigned particle without mass weighting. Empty cells give zero and particles outside all cells are excluded.",
        "density": "Sum mass per cell and divide by its measure. With physical kpc axes and Msol masses this gives Msol/kpc³ on r shells or Msol/kpc² on rxy rings.",
        "number_density": "Divide the unweighted count by cell measure, giving inverse volume on spherical shells and inverse area on projected rings.",
        "enclosed_mass": "The prefix sum of binned masses starts at the first edge. A 1D empty shell adds zero. Unbinned interior mass is excluded, so start at zero for a complete spherical mass profile.",
        "gas_fraction": "Divide gas mass by all selected mass in the cell. Missing gas in an occupied cell gives zero, while a zero or nonfinite total gives NaN.",
    },
)

_group(
    "rxy",
    "sim",
    "particle masses and smoothing lengths in smooth. This example requires the compiled gravity solver",
    "The tree uses Plummer softening when smooth lengths are supplied. An outward force still contributes positively to this legacy estimator.",
    {
        "vcirc": "At each radial centre R, return sqrt(R mean(|a|)) in km/s from eight evenly spaced points on the xy circle."
    },
)

_group(
    "rxy",
    "sim",
    "masses for all gravitating families",
    "Use positive centres R on r or rxy. The default spherical model includes all selected mass strictly inside the 3D radius R, including any interior below the first bin.",
    {
        "rotation_enclosed_mass": (
            "enclosed_mass",
            "M(<R) is in Msol and stays spherical even with method='midplane'.",
        ),
        "v_circ": "For spherical gravity v_c = sqrt(G M(<R)/R) in km/s. The midplane option uses four signed inward accelerations, giving NaN for a negative mean inward force.",
        "omega": "The circular orbit frequency Ω = v_c/R is in km/s/kpc. It does not measure the angular speed of a density pattern.",
        "kappa_squared": "κ² = 2 Ω² d ln(R v_c)/d ln R in (km/s/kpc)². Estimate the slope between adjacent positive speeds, respecting gaps and retaining negative κ².",
        "kappa": "Take sqrt(2 (v_c/R)² d ln(R v_c)/d ln R) in km/s/kpc with unequal log spacing. Missing or zero speeds split the fit. Isolated samples and negative κ² give NaN.",
    },
    factory="rotation_curve()",
)

_group(
    "r",
    "sim",
    "masses and rest-frame velocities",
    "Exclude the origin. In each spherical shell, subtract the mass-weighted mean of each component and take population moments using positive masses.",
    {
        "beta": "β = 1 − (σ_theta² + σ_phi²)/(2 σ_r²). Positive β favours radial motion. Zero radial variance gives NaN.",
        "sigma_r": "σ_r is the square root of the weighted variance of v·r̂ in km/s.",
        "sigma_theta": "σ_theta is the RMS residual along the polar unit vector e_phi × r̂ in km/s.",
        "sigma_phi": "σ_phi is the RMS azimuthal residual in km/s, taking the +y direction on the polar axis.",
    },
)

_group(
    "rxy",
    "sim",
    "all mass components, stellar rest-frame velocities and gas sound speed cs",
    "Use face-on thin-disc rings with κ from the full selected spherical mass model. Restricting the grid to one family also restricts gravity.",
    {
        "toomre_q_star": "Q_* = κ σ_R/(3.36 G Σ_*) uses mass-weighted cylindrical radial dispersion and stellar surface density.",
        "toomre_q_gas": "Q_g = κ c/(π G Σ_g) uses c = sqrt(Σ m cs²/Σ m) and gas surface density.",
        "toomre_q_rw": "The Romeo–Wiegert estimate uses 1/Q = 1/min(S,T) + W/max(S,T), where S = κ σ_R/(π G Σ_*), T = κ c/(π G Σ_g) and W = 2 σ_R c/(σ_R²+c²). Use stellar dispersion σ_R and gas RMS sound speed c. Require both components and at least two positive-mass off-axis stars. Zero support gives Q = 0.",
    },
)

_HARMONIC = {
    "amplitude": "The dimensionless amplitude is |C_m|. Perfect alignment modulo 2π/m gives unity for m > 0.",
    "phase": "The phase is arg(C_m) in radians. Mode zero and |C_m| ≤ 10⁻¹² give NaN.",
    "angle": "Orientation is −arg(C_m)/m in radians modulo 2π/m. Mode zero and |C_m| ≤ 10⁻¹² give NaN.",
    "pattern_speed": "With fixed ring membership, Ω_p = Re(Σ w_j φ̇_j/Σ w_j) in km/s/kpc, with φ̇ = (x v_y − y v_x)/R². No radial flux term is included. Mode zero and |C_m| ≤ 10⁻¹² give NaN.",
    "coefficient": "The coefficient is complex and dimensionless. With the negative exponential convention its phase is −m times the physical orientation.",
    "count": "Count each assigned particle with positive mass and R > 0 once, even below min_particles.",
    "mass": "Sum the masses in Msol of the contributing particles, even below min_particles.",
    "inertia_pattern_speed": "For z = x + i y and ż = v_x + i v_y, Ω = Im(Σ M z ż / Σ M z²) in km/s/kpc. This is always a quadrupole with radial weighting. An undersampled ring or |Σ M z²| ≤ 10⁻¹² Σ M |z|² gives NaN.",
}
for _key, _text in _HARMONIC.items():
    _base = {"amplitude": "A", "phase": "phase", "angle": "angle", "pattern_speed": "pattern_speed"}.get(_key)
    # Numbered shortcuts use the m=1 through m=6 registrations. Request m=7
    # to exercise the general factory implementation for these four fields.
    for _m in range(1, 8) if _base else (2,):
        _name = f"{_base}{_m}" if _base and _m <= 6 else f"fourier_{_key}"
        _definition = "Use face-on rxy rings. Only positive masses M_j at R > 0 contribute."
        if _key not in ("count", "mass", "inertia_pattern_speed"):
            _mode = f"m = {_m}" if _m <= 6 else "the requested mode m"
            _definition += (
                f" For {_mode}, w_j = M_j exp(−i m φ_j) and C_m = Σ w_j / Σ M_j. Undersampled rings give NaN."
            )
        _group(
            "rxy",
            "sim.star",
            "stellar masses" + (" and rest-frame velocities" if "speed" in _key else ""),
            _definition,
            {_name: (_key, _text)},
            factory=f"fourier(m={_m})" if _name.startswith("fourier_") else "",
        )

_spin: dict[str, str | tuple[str, str]] = {
    "count": "Count particles in each radial bin, keeping the same membership for all spin components.",
    "mass": "The denominator of specific angular momentum is Σ m in Msol over the same radial bin.",
    "angle_deg": "Form the angle in degrees between total angular momentum and the reference direction (default +z). A vanishing total spin has no defined direction.",
    "retrograde_fraction": "Divide mass with (r × v)·reference < 0 by the selected bin mass. Perpendicular spins enter only the denominator.",
}
for _coordinate in "xyz":
    _spin[f"angular_momentum_{_coordinate}"] = (
        f"Sum m (r × v)_{_coordinate} in Msol kpc km/s. The sign follows the right-hand rule."
    )
    _spin[f"specific_angular_momentum_{_coordinate}"] = (
        f"Compute Σ m (r × v)_{_coordinate} / Σ m in kpc km/s. Zero mass gives NaN."
    )
_group(
    "r",
    "sim",
    "masses and rest-frame velocities",
    "The 3D cross product uses the current origin and velocity frame, including for rxy membership.",
    _spin,
    prefix="spin_",
    factory="spin()",
)

_group(
    "r",
    "sim.gas",
    "gas masses, element mass fractions O and H and oxygen source mass fraction O_II",
    "Use element mass fractions X and Y in [0,1]. The number ratio N = (Σ w X / Σ w Y) (A_Y/A_X) uses atomic masses A and defaults to mass weights w. A zero denominator gives NaN.",
    {
        "count": "Count assigned particles before forming a weighted chemical budget.",
        "numerator_mass": "Sum m X in Msol independently of the weighting field used for N.",
        "denominator_mass": "Sum m Y in Msol independently of the weighting field used for N.",
        "weight": "Sum the nonnegative weights w in the chosen field's units before weighting either element.",
        "number_ratio": "Take the ratio of two weighted totals, so particles with Y = 0 can still contribute X.",
        "log": ("log_abundance", "Output 12 + log10(N) for N > 0, otherwise NaN."),
        "relative": (
            "relative_abundance",
            "Output log10(N/solar_ratio) in dex with an explicit positive solar number ratio. Nonpositive N gives NaN.",
        ),
        "source_mass": (
            'source_mass["O_II"]',
            "Sum m X_source in Msol. On every particle the source fractions together must fit within X.",
        ),
        "source_fraction": (
            'source_fraction["O_II"]',
            "Divide Σ m X_source by Σ m X, giving NaN for zero numerator-element mass. The source budget may be incomplete.",
        ),
    },
    prefix="abundance_",
    factory='abundance("O", "H", solar_ratio=4.9e-4, source_fields=("O_II",))',
)

_group(
    "rxy",
    "sim.star",
    "a stellar linear luminosity field blue",
    "Use consecutive bands for colours. For magnitude inputs enable magnitudes=True to sum 10^(−0.4 mag) before converting back.",
    {
        "photometry_band": (
            'magnitude["blue"]',
            "Compute ZP − 2.5 log10(Σ L) per radial bin for linear luminosities, with zero point ZP defaulting to zero. Empty or zero-light bins give NaN.",
        )
    },
    factory='photometry("blue")',
)

_group(
    "rxy",
    "sim",
    "the intended foreground lens mass selection",
    "Use contiguous projected annuli with edges a and b in physical kpc and include all intended lens mass along the line of sight. Σ and Σ_crit use Msol/kpc².",
    {
        "lensing_annular_mass": (
            "annular_mass",
            "Sum selected mass assigned to this annulus in Msol before any background correction.",
        ),
        "lensing_enclosed_mass": (
            "enclosed_mass",
            "Add cumulative annular masses through b to projected mass inside the first edge, in Msol.",
        ),
        "lensing_sigma": (
            "sigma",
            "Σ = M_ring/[π(b²−a²)] − background. Subtraction changes convergence but cancels from excess surface density.",
        ),
        "lensing_mean_sigma": (
            "mean_sigma",
            "Σ_mean = M_projected(enclosed to b)/(π b²) − background. Include mass interior to the grid.",
        ),
        "delta_sigma": "ΔΣ = Σ_mean(enclosed to b) − Σ_ring. A uniform surface density offset cancels.",
        "lensing_kappa": (
            "kappa",
            "κ = Σ_ring/Σ_crit after subtracting background. A foreground source has infinite critical density and zero convergence.",
        ),
        "lensing_tangential_shear": (
            "tangential_shear",
            "γ_t = (Σ_mean − Σ_ring)/Σ_crit at outer edge b. This is shear before any reduced-shear correction.",
        ),
    },
    factory='lensing("1e9 Msol kpc^-2")',
)

_group(
    "r",
    "sim",
    "all gravitating families, masses and gas cooling times tcool",
    "Use contiguous half-open spherical shells. At physical radius r, t_ff² = C r³/(G M), with C = π²/8 by default or 2 for definition='local'. All selected mass inside r contributes. Zero enclosed mass gives NaN.",
    {
        "radius": "Use the arithmetic midpoint of each pair of edges in physical kpc.",
        "enclosed_mass": "Measure M(<r) in Msol at shell midpoints. Set boundary='inclusive' to include equal-radius ties.",
        "time": ("free_fall_time", "Report the nonnegative root in Gyr at each shell midpoint."),
        "cooling_mass_fraction": "Divide gas mass with a finite cooling time by all gas mass in the shell. With a loss rate, require a positive specific loss.",
        "cooling_time": "Compute the gas-mass-weighted mean of finite cooling times in Gyr. With a supplied specific loss rate L > 0 use t_c = u/L.",
        "cooling_to_free_fall": "Divide the gas-mass-weighted mean of finite cooling times by t_ff at the shell midpoint. Individual particle free-fall times do not enter this ratio.",
        "paired_mass": "Sum gas mass in Msol where both t_c and t_ff evaluated at each particle's own radius are finite.",
        "mean_cooling_to_free_fall": "Compute Σ m_i (t_c,i/t_ff,i) / Σ m_i over gas with both times finite at its own radius. Each particle is divided before averaging.",
        "ratio_of_means": "Compute Σ m_i t_c,i / Σ m_i t_ff,i on the same paired gas particles. Use each particle's radius for t_ff,i and divide only after summation.",
    },
    prefix="free_fall_",
    factory='free_fall(cooling_time_field="tcool")',
)

_group(
    "r",
    "sim",
    "all gravitating families and gas fields rho, specific energy u and cooling time tcool",
    "Use contiguous half-open spherical shells. Enclosed quantities include any core below the first edge. Ratios with nonpositive denominators give NaN.",
    {
        "radius": "r is the arithmetic midpoint in physical kpc used to evaluate the pressure gradient and dynamical times.",
        "enclosed_mass": "Sum all selected mass at radii strictly below the shell's outer edge, in Msol.",
        "enclosed_gas_mass": "Sum gas mass strictly inside each shell's outer edge in Msol, including interior shells.",
        "enclosed_stellar_mass": "Sum stellar mass strictly inside each shell's outer edge in Msol, using current particle masses.",
        "midpoint_mass": "M_mid is the mass of all selected particles strictly inside the shell's midpoint r, in Msol.",
        "baryon_fraction": "Divide enclosed gas plus stellar mass by enclosed all-family mass at the outer edge. Other families enter only the denominator.",
        "baryon_retention": "At the outer edge divide (M_gas + M_star)/M_all by the supplied cosmic baryon fraction in (0, 1].",
        "gas_mass": "Sum gas mass within each shell in Msol. This is a differential profile.",
        "density": "Compute ρ_shell = Σ m / Σ (m/ρ) for gas inside the shell in Msol/kpc³. The denominator is occupied gas volume.",
        "pressure": "Average thermal P over occupied gas volume using V_i = m_i/ρ_i. Default P_i = (γ−1) ρ_i u_i with γ = 5/3. Output units are Msol kpc⁻¹ Gyr⁻².",
        "pressure_gradient": "Differentiate volume-averaged thermal P at shell midpoints with one-sided ends. Require two or more consecutive finite pressures. Units are Msol kpc⁻² Gyr⁻².",
        "hydrostatic_mass": "M_HSE = −r² (dP/dr)/(G ρ_shell) in Msol assumes spherical thermal pressure support. Rising pressure gives negative estimates.",
        "pressure_support": "Divide the thermal hydrostatic estimate −r² (dP/dr)/(G ρ_shell) by M_mid at the same radius. Unity corresponds to thermal balance.",
        "free_fall_time": "Use the local timescale sqrt(2 r³/(G M_mid)) in Gyr at physical midpoint r.",
        "cooling_time": "Return Σ m t_c / Σ m over cooling gas in Gyr. Use stored finite times or t_c = u/loss only for positive specific energy loss.",
        "cooling_mass_fraction": "Divide shell gas mass admitted to the cooling average by shell gas mass. With a rate field only positive specific losses count.",
        "cooling_to_free_fall": "Divide the mass-weighted mean time of cooling gas by sqrt(2 r³/(G M_mid)) at the shell midpoint.",
    },
    prefix="equilibrium_",
    factory='equilibrium(cosmic_baryon_fraction=0.16, cooling_time_field="tcool")',
)

_group(
    "r",
    "sim.gas",
    "gas mass, density rho, temperature temp, number densities ne and nH and cooling time tcool",
    "Use contiguous half-open spherical shells on gas. Temperature cuts in K assign ties to the hotter phase. The example selects T ≥ 10⁶ K.",
    {
        "count": "Count the gas elements in this temperature phase, with unit weight and zero for empty cells.",
        "mass": "Sum m in Msol over the chosen phase in the shell. Empty phases contribute zero.",
        "volume": "Sum m_i/ρ_i in kpc³ for gas in the chosen phase. This is occupied volume, independent of geometric shell volume.",
        "mass_fraction": "Divide phase mass by all gas mass in the shell. A shell without gas mass gives NaN.",
        "volume_fraction": "Divide Σ m_i/ρ_i in this phase by Σ m_i/ρ_i across all gas phases in the same shell. A zero denominator gives NaN.",
        "emission_measure": "Compute Σ n_e n_H V in cm⁻³ with V = m/ρ, using number densities in cm⁻³ and gas volumes in cm³.",
        "entropy": "Mass-average the individual proxies k_B T/n_e^(2/3) in keV cm². A positive-mass contributor with zero electron density invalidates the mean.",
        "temperature": "Compute Σ m_i T_i / Σ m_i in K over this phase only. A phase with zero mass gives NaN.",
        "cooling_mass_fraction": "Divide the mass entering the cooling mean by mass in this phase. For specific loss rates use only positive losses.",
        "cooling_time": "Mass-average gas cooling times within this phase in Gyr. A rate field gives u/loss for positive specific losses only.",
    },
    prefix="cgm_",
    factory='cgm(temperature_cuts=[1e6], cooling_time_field="tcool").phases[1]',
)

_group(
    "r",
    "sim.gas",
    "gas mass, density rho and thermal sound speed cs",
    "Compute λ_J = c_eff sqrt(π/(G ρ)) and M_J = π ρ λ_J³/6 per gas element. Optionally add unresolved 3D dispersion σ via c_eff² = cs² + σ²/3 before binning.",
    {
        "count": "Count assigned gas elements, requiring positive density and mass for the local estimates.",
        "gas_mass": ("mass", "Sum m in Msol over the gas elements used in this radial bin."),
        "length": ("jeans_length", "Report Σ m λ_J / Σ m in physical kpc over the radial bin."),
        "mass": ("jeans_mass", "Report Σ m M_J / Σ m in Msol over the radial bin."),
        "length_ratio": "Mass-average λ_J/Δx over particles. The default length Δx is (m/ρ)^(1/3).",
        "mass_ratio": "Mass-average M_J/Δm over particles. The default resolution mass Δm is the individual gas mass.",
        "unresolved_mass_fraction": "Divide mass failing either λ_J/Δx ≥ min_length_ratio or M_J/Δm ≥ min_mass_ratio by total gas mass. Each threshold defaults to one.",
    },
    prefix="jeans_",
    factory="jeans()",
)

_group(
    "rxy",
    "sim",
    "gas masses plus stellar birth masses massform and formation times tform at observation time 1 Gyr",
    "Use the same projected annuli or Cartesian pixels for gas and stars. Recent rates include both endpoints of the time window and reject negative formation times.",
    {
        "sfr": "Sum stellar birth masses formed within the window and divide by its full duration in years to obtain Msol/yr.",
        "sfr_surface_density": "Divide recent stellar birth mass by the full window duration and physical area, in Msol yr⁻¹ kpc⁻².",
        "depletion_time": "Divide current gas mass by recent stellar birth mass per unit time. Convert the ratio to Gyr. A zero rate gives NaN.",
    },
    factory='star_formation(window="100 Myr", now="1 Gyr")',
)

_group(
    "rxy",
    "sim",
    "gas masses and an instantaneous gas rate field instant in Msol/yr",
    "Use gas within projected annuli or Cartesian pixels. No stellar birth fields or snapshot time are needed.",
    {
        "gas_mass": "Sum current gas mass in each projected cell in Msol, independent of its star formation activity.",
        "gas_surface_density": "Divide gas mass by physical projected area, converting the result to Msol/pc².",
        "gas_sfr": "Sum instantaneous rates from gas_sfr_field in each cell in Msol/yr without a stellar age window.",
        "gas_sfr_surface_density": "Divide summed instantaneous gas rates by physical area in Msol yr⁻¹ kpc⁻².",
        "gas_depletion_time": "Divide current gas mass by the sum of instantaneous rates in gas_sfr_field and convert to Gyr. A zero rate gives NaN.",
    },
    factory='star_formation(gas_sfr_field="instant")',
)

_group(
    "xy",
    "sim.gas",
    "gas masses",
    "On a continuous Cartesian grid CIC shares the field among adjacent centres. NGP uses cell membership. Nonperiodic deposition excludes particle centres outside the grid.",
    {
        "deposit_values": (
            "values",
            "With no weight_field, output Σ K_i F_i in field units with K_i the fraction assigned to this cell. With weights w, divide Σ K_i w_i F_i by Σ K_i w_i.",
        ),
        "deposit_density": (
            "density",
            "Divide the deposited sum by physical cell measure. For projected mass this gives a surface density. Use an unweighted sum.",
        ),
        "deposit_cell_measure": (
            "cell_measure",
            "Multiply physical axis widths for each cell. In 2D with physical kpc edges this yields area in kpc².",
        ),
    },
    factory='deposit("mass", method="cic")',
)
_group(
    "xy",
    "sim.gas",
    "gas mass and temperature temp",
    "Set weight_field for a weighted mean. The example uses continuous Cartesian pixels with mass weighting.",
    {
        "deposit_weight": (
            "weight",
            "Return Σ K_i w_i in weight units, the deposited denominator of Σ K_i w_i F_i / Σ K_i w_i. K_i is the fraction assigned to this cell.",
        )
    },
    factory='deposit("temp", weight_field="mass")',
)

_group(
    "xy",
    "sim.gas",
    "gas density rho, temperature temp and integer particle IDs iord",
    "Per cell, compare finite scalar target values and select the first tied row in the input. Check valid before interpreting placeholders.",
    {
        "group_id": "Use the zero-based flat cell number in grid order to join measurements. It identifies a bin even when the bin is empty.",
        "index": "The index addresses a row of the selected particle view and equals −1 if no finite candidate exists.",
        "id": "Take the exact integer particle ID at the winning index. Zero can be either a valid ID or a placeholder.",
        "valid": "The Boolean mask is true exactly when at least one assigned particle has a finite target value.",
        "tie_count": "Count candidates equal to the chosen minimum or maximum. A cell without a finite candidate has count zero.",
        "value": "Read the observed minimum or maximum in the target field's units. Missing floating values use NaN and missing integers use zero.",
        "sample": (
            'sample("temp")',
            "Gather a companion field from the winning row without optimizing the companion. Select a zero-based component for vector fields.",
        ),
    },
    prefix="extrema_",
    factory='extrema("rho", mode="max")',
)

_group(
    "xy",
    "sim.star",
    "stellar masses and rest-frame velocities",
    "Take the remaining Cartesian axis as the positive line of sight. Use w = mass by default and subtract systemic_velocity before forming moments. A zero total weight gives undefined velocity moments.",
    {
        "count": "Count all assigned tracers in the pixel, including any with zero statistical weight.",
        "weight": "The pixel weight Σ w normalizes the first and second velocity moments and retains the supplied weight units.",
        "velocity": "Mean recession velocity is V = Σ w v_los / Σ w in km/s.",
        "dispersion": "Use population dispersion sqrt(Σ w (v_los − V)² / Σ w) in km/s about pixel mean V.",
        "v_rms": "Use sqrt(V² + σ²) in km/s, including both pixel mean velocity V and population dispersion σ.",
    },
    prefix="los_",
    factory="kinematics()",
)

_group(
    "xy",
    "sim.gas",
    "gas mass, density rho, number density nH and temperature temp",
    "Sum particle counts of the species in each Cartesian pixel and divide by physical area in cm². A supplied number density n contributes n m/ρ particles per gas element.",
    {
        "column_density": "The total column in cm⁻² adds every temperature phase, including any phase at a cut.",
        "phase_column": (
            "phase_columns[1]",
            "The selected column in cm⁻² includes the lower temperature cut and excludes the upper. The example selects T ≥ 10⁶ K.",
        ),
    },
    factory='column_density("nH", temperature_cuts=[1e6])',
)

_group(
    "xy",
    "sim.gas",
    "gas mass, positive density rho, electron density ne, temperature temp and rest-frame velocities",
    "Use optically thin gas on two Cartesian axes. Assign each full gas volume V = m/ρ to the pixel of its centre. A denotes the physical pixel area.",
    {
        "pixel_area": "A = Δx Δy in kpc² for an xy grid. The returned shape follows bin axis order.",
        "optical_depth": "Thomson depth τ = σ_T Σ n_e V / A is dimensionless, with electron number density n_e and Thomson cross section σ_T.",
        "compton_y": "Thermal SZ y = σ_T Σ n_e V k_B T / (A m_e c²) is dimensionless. Use electron number densities and absolute gas temperatures.",
        "ksz_delta_t_over_t": "Kinetic SZ ΔT/T = −σ_T Σ n_e V v_los / (A c). Positive velocity along the unused axis gives a negative contribution.",
    },
)
_group(
    "xy",
    "sim.gas",
    "gas mass, positive density rho and band emissivity emission in erg s⁻¹ cm⁻³",
    "Sum gas elements by centre in Cartesian pixels with V = m/ρ. Supply a source-frame band emissivity ε or a coefficient Λ giving ε = n_e n_H Λ.",
    {
        "xray_luminosity": "Compute L = Σ ε V in erg/s. The caller supplies the emission model and energy band.",
        "xray_surface_brightness": "Compute Σ ε V / (4π A) in erg s⁻¹ cm⁻² sr⁻¹ for physical area A. Absorption and cosmological dimming are omitted.",
    },
    factory='gas_projection(sz=False, emissivity_field="emission")',
)

_group(
    "xy",
    "sim.gas",
    "gas mass, rho, temp, number densities ne and nH, velocities and X-ray emissivity emission in erg s⁻¹ cm⁻³",
    "Use Cartesian gas pixels with min_temperature ≤ T < max_temperature (K), omitting the upper cut by default. V = m/ρ is gas volume. A zero total weight gives NaN for the associated mean.",
    {
        "count": "Count assigned gas elements passing the temperature cuts, independent of their luminosities.",
        "mass": "Sum the masses in Msol of the temperature-selected gas elements in each pixel.",
        "mass_weighted_temperature": "Compute Σ m T / Σ m in K, weighting individual selected elements by gas mass.",
        "emission_measure": "The volume-integrated emission measure is Σ n_e n_H V in cm⁻³. It is independent of the specified X-ray coefficient.",
        "emission_weighted_temperature": "Compute Σ w T / Σ w in K for w = n_e n_H V, using the volume-integrated emission measure of each element.",
        "spectroscopic_weight": "Sum n_e² V (k_B T)^(−3/4) in cm⁻³ keV⁻³/⁴, taking the thermal energy in keV.",
        "spectroscopic_temperature": "The spectroscopic-like proxy is Σ w T / Σ w in K with w = n_e² V (k_B T)^(−3/4). It is an approximation to a spectral fit.",
        "xray_luminosity": "Sum ε V in erg/s for the supplied band, using volume emissivity ε directly or ε = n_e n_H Λ from a band coefficient Λ.",
        "xray_temperature": "Compute Σ L T / Σ L in K with L the luminosity of each gas element in the supplied X-ray band.",
        "velocity": "Compute Σ w v_los / Σ w in km/s along the remaining axis. A specified X-ray band uses luminosity weights, otherwise use n_e n_H V.",
        "dispersion": "Compute sqrt(Σ w (v_los − mean)² / Σ w) in km/s along the remaining axis, weighted by band luminosity if supplied or by n_e n_H V otherwise.",
    },
    prefix="spectroscopy_",
    factory='spectroscopy(min_temperature=1e6, emissivity_field="emission")',
)


def derived_sections(name: str, metadata: dict) -> dict[str, str]:
    """Compile one scientific definition and a tested measurement on a preloaded snapshot."""
    if name not in _COLUMNS:
        # Discovery alone cannot infer the physics or select an appropriate snapshot.
        return {
            "Notes": f"Inspect the input requirements and version declared by {metadata['module']} before using this column.",
            "Examples": (
                ">>> from pynbodyext.calculate.bins.extensions import describe\n"
                f">>> column = describe({name!r})\n"
                f">>> assert column['name'] == {name!r}"
            ),
        }
    column = _COLUMNS[name]
    if metadata.get("hidden") and not column.expression.startswith("grid.queries."):
        raise ValueError(f"Use a factory for hidden derived column {name}")
    if column.axis == "xy":
        geometry = 'Bin1D("x", edges=[-3, 0, 3]) @ Bin1D("y", edges=[-3, 0, 3])'
    else:
        geometry = f'Bin1D("{column.axis}", edges=[0, 1, 2, 3], include_rightmost=False)'
    frame = "centred, face-on" if column.axis == "rxy" else "centred"
    example = (
        f"Use a {frame} snapshot sim with physical kpc positions and {column.inputs}.\n\n"
        ">>> from pynbodyext.calculate import Bin1D\n"
        f">>> plan = {geometry}\n"
        f">>> grid = plan({column.sample})\n"
        f">>> key = {column.expression}\n"
        ">>> value = grid[key]\n"
        ">>> assert value.shape == grid.shape_bins"
    )
    return {"Notes": column.notes, "Examples": example}
