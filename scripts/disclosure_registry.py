"""Describe built-in registrations while compiling the offline disclosure catalogue."""

from __future__ import annotations

import re

# Prefer the public API summary for a named operation. These exceptions cover
# private adapters, compatibility wrappers and multi-sentence API descriptions.
_POSTS = {
    "value.as_image": "Convert a measured two-dimensional field into an image in detector row and column order.",
    "value.as_profile": "Extract selected columns from a one-dimensional grid as a detached profile.",
    "value.as_volume": "Recover a Cartesian volume from a measured three-dimensional field in a legacy recipe.",
    "value.bin_columns": "Bind versioned column requests for evaluation in the source grid's frame.",
    "value.observation_image": "Select a named scalar image or linear band from a measured observation.",
    "value.observe": "Apply a saved camera and output configuration to a volume to produce an observation.",
    "value.volume_plan": "Expose a measured three-dimensional field as a Cartesian volume for further volume operations.",
}

_FACTORIES = {
    "cgm": "Select gas budgets and thermodynamic profiles by temperature phase in spherical shells.",
    "free_fall": "Compare gas cooling with gravitational free fall at shell midpoints or individual gas positions.",
    "lensing": "Request annular surface densities, convergence and tangential shear for a supplied critical density.",
    "spectroscopy": "Select projected temperatures, luminosity and velocity moments for gas in a temperature interval.",
    "star_formation": "Compare recent stellar birth rates with optional instantaneous gas rates and depletion times.",
}

_GROUPS = {
    "axes": {
        "algorithms": "Choose linear, logarithmic or quantile spacing for bin edges.",
        "measure_types": "Assign each bin a linear width, projected annular area or spherical shell volume.",
        "measures": "List physical measure overrides registered for individual axis aliases or field names.",
        "properties": "Inspect each bin's centre, lower and upper bounds or width along an axis.",
    },
    "image_views": {
        "display": "Display an image, draw contours or map values to colours using its detector coordinates.",
        "post": "Apply registered image postprocessors to measured pixels, including morphology and smoothing.",
        "process": "Access numerical image operations for smoothing, noise, composition and morphology.",
    },
    "syntax": {
        "density": "Divide a field sum or particle count by the physical bin measure.",
        "examples": "Inspect how the query parser separates transforms, weights, percentile levels and density requests.",
        "pipeline": "Apply field transforms in order before a per-bin statistic with an optional weight field.",
        "statistics": "Match statistic tokens case-insensitively, including decimal percentile levels from 0 to 100.",
    },
    "statistics": {
        "disp": "Measure the population standard deviation about each bin's optionally weighted mean.",
        "max": "Select the largest finite particle value in each bin without weighting.",
        "mean": "Compute the arithmetic mean in each bin, optionally weighting individual particles.",
        "min": "Select the smallest finite particle value in each bin without weighting.",
        "rms": "Take the square root of the optionally weighted mean square about zero in each bin.",
        "skewness": "Measure asymmetry through the third standardized moment, undefined for zero spread.",
        "sum": "Accumulate particle values or their products with weights without dividing by the total weight.",
        "variance": "Measure population variance about each bin's mean in squared field units.",
    },
    "transforms": {
        "abs": "Take each particle value's absolute magnitude before bin reduction.",
        "log": "Take the natural logarithm of each particle value before bin reduction.",
        "log10": "Take the base-ten logarithm of each particle value before bin reduction.",
        "sqrt": "Take the square root of each particle value before bin reduction.",
        "square": "Square each particle value before bin reduction.",
    },
}

# The numbered aliases and arbitrary-mode factory share a Fourier convention.
_HARMONICS = {
    "A": "Measure the mass-normalized amplitude of the {mode} Fourier harmonic in each projected ring.",
    "phase": "Return the complex phase of the {mode} mass harmonic in radians for each projected ring.",
    "angle": "Measure the physical orientation of the {mode} harmonic as minus its phase divided by the mode number.",
    "pattern_speed": "Estimate the instantaneous {mode} pattern speed in each projected ring using particle velocities.",
}

# Most derived columns have no Python function of their own. Their registrations
# can share a numerical kernel while selecting different denominators or weights.
_DERIVED = {
    "count": "Count particles assigned to each bin, returning zero for empty bins.",
    "measure": "Multiply the effective physical measures of the bin axes to obtain each cell's extent.",
    "density": "Divide the summed particle mass by each bin's physical measure.",
    "number_density": "Divide the particle count by each bin's physical measure.",
    "enclosed_mass": "Accumulate the measured mass in bin order, treating empty profile shells as zero.",
    "gas_fraction": "Divide the gas mass by the total mass of all selected families in each bin.",
    "vcirc": "Estimate circular speed from the mean acceleration magnitude sampled around each midplane circle.",
    "v_circ": "Compute circular speed at bin centres from spherical enclosed mass or signed midplane gravity.",
    "rotation_enclosed_mass": "Sum all selected mass strictly inside the sphere at each rotation-curve sampling radius.",
    "omega": "Divide circular speed by radius to obtain the orbital angular frequency at each bin centre.",
    "kappa_squared": "Estimate squared epicyclic frequency from the rotation curve, retaining negative values.",
    "kappa": "Estimate the epicyclic frequency from the rotation curve where its squared value is nonnegative.",
    "beta": "Compare tangential and radial velocity variances to measure orbital anisotropy in spherical shells.",
    "sigma_r": "Measure the mass-weighted dispersion of radial velocities in spherical shells.",
    "sigma_phi": "Measure the mass-weighted dispersion of azimuthal velocities in spherical shells.",
    "sigma_theta": "Measure the mass-weighted dispersion of polar velocities in spherical shells.",
    "toomre_q_star": "Estimate stellar Toomre Q from radial dispersion, surface density and epicyclic frequency.",
    "toomre_q_gas": "Estimate gas Toomre Q using the mass-weighted RMS sound speed for thermal support.",
    "toomre_q_rw": "Combine stellar and gas stability using the Romeo-Wiegert thin-disc approximation.",
    "fourier_coefficient": "Average the complex wave exp(-i m phi) with particle mass weights in each projected ring.",
    "fourier_count": "Count positive-mass particles off the rotation axis contributing to each ring's harmonics.",
    "fourier_mass": "Sum the off-axis particle mass used to normalize each ring's Fourier coefficients.",
    "fourier_inertia_pattern_speed": "Estimate the quadrupole pattern speed from the time derivative of the planar inertia tensor.",
    "abundance_count": "Count selected particles in each radial abundance bin.",
    "abundance_numerator_mass": "Sum the mass of the numerator element in each radial bin.",
    "abundance_denominator_mass": "Sum the mass of the denominator element in each radial bin.",
    "abundance_weight": "Sum the particle weights used for the abundance ratio in each radial bin.",
    "abundance_number_ratio": "Convert the ratio of weighted element budgets to a number ratio using atomic masses.",
    "abundance_log": "Report twelve plus the base-ten logarithm of the elemental number ratio.",
    "abundance_relative": "Express the elemental number ratio in dex relative to the supplied solar ratio.",
    "abundance_source_mass": "Sum the numerator element mass attributed to one enrichment source in each radial bin.",
    "abundance_source_fraction": "Divide one enrichment source's contribution by the total numerator element mass.",
    "cgm_count": "Count gas elements in a selected temperature phase within each spherical shell.",
    "cgm_mass": "Sum gas mass in a selected temperature phase within each spherical shell.",
    "cgm_volume": "Sum the occupied gas volumes in a temperature phase using mass divided by density.",
    "cgm_mass_fraction": "Divide a temperature phase's gas mass by the shell's gas mass across all phases.",
    "cgm_volume_fraction": "Measure a phase's share of the occupied gas volume across all phases in its shell.",
    "cgm_emission_measure": "Integrate electron density times hydrogen density over the selected gas phase in each shell.",
    "cgm_entropy": "Mass-average the entropy proxy kT divided by electron density to the two-thirds power within a gas phase.",
    "cgm_temperature": "Measure the mass-weighted gas temperature for one phase in each shell.",
    "cgm_cooling_mass_fraction": "Measure the fraction of a phase's gas mass contributing to its cooling-time estimate.",
    "cgm_cooling_time": "Mass-average the cooling time of cooling gas in a selected phase and shell.",
    "equilibrium_radius": "Return the physical midpoint radius of each spherical shell in kpc.",
    "equilibrium_enclosed_mass": "Sum all selected mass inside the outer boundary of each spherical shell.",
    "equilibrium_enclosed_gas_mass": "Sum the gas mass enclosed by each shell's outer boundary.",
    "equilibrium_enclosed_stellar_mass": "Sum the stellar mass enclosed by each shell's outer boundary.",
    "equilibrium_midpoint_mass": "Sum all selected mass inside each shell's midpoint radius for the gravity estimate.",
    "equilibrium_baryon_fraction": "Divide the enclosed gas and stellar mass by the total enclosed mass.",
    "equilibrium_baryon_retention": "Normalize the enclosed baryon fraction by the supplied cosmic baryon fraction.",
    "equilibrium_gas_mass": "Sum the gas mass within each shell separately from its enclosed interior.",
    "equilibrium_density": "Divide shell gas mass by the volume occupied by its gas elements.",
    "equilibrium_pressure": "Compute the volume-weighted thermal pressure of the gas in each shell.",
    "equilibrium_pressure_gradient": "Differentiate the shell pressure profile with respect to physical radius.",
    "equilibrium_hydrostatic_mass": "Infer enclosed mass from the thermal pressure gradient and gas density under hydrostatic equilibrium.",
    "equilibrium_pressure_support": "Divide hydrostatic mass by the measured mass enclosed at the shell midpoint.",
    "equilibrium_free_fall_time": "Estimate local free-fall time from the enclosed mass at each shell midpoint.",
    "equilibrium_cooling_mass_fraction": "Measure the fraction of shell gas mass contributing to the equilibrium cooling estimate.",
    "equilibrium_cooling_time": "Compute the mass-weighted cooling time of the cooling gas in each equilibrium shell.",
    "equilibrium_cooling_to_free_fall": "Divide shell gas cooling time by the local free-fall time at the midpoint.",
    "free_fall_radius": "Return the shell midpoint radii in physical kpc used to evaluate free fall.",
    "free_fall_enclosed_mass": "Sum the mass within each midpoint radius using the selected strict or inclusive boundary.",
    "free_fall_time": "Estimate gravitational free-fall time at each shell midpoint using the selected definition.",
    "free_fall_cooling_mass_fraction": "Measure the fraction of shell gas mass with a finite cooling time.",
    "free_fall_cooling_time": "Mass-average finite gas cooling times within each spherical shell.",
    "free_fall_cooling_to_free_fall": "Divide the shell's mean cooling time by the free-fall time evaluated at its midpoint.",
    "free_fall_paired_mass": "Sum gas mass with both finite cooling and finite particle free-fall times.",
    "free_fall_mean_cooling_to_free_fall": "Mass-average the individual gas particles' cooling-to-free-fall time ratios within each shell.",
    "free_fall_ratio_of_means": "Divide the mass-weighted mean cooling time by the mean free-fall time of the same gas particles.",
    "extrema_group_id": "Identify each grid cell by its zero-based flat bin number.",
    "extrema_id": "Return the winning particle's integer ID, using zero as a placeholder in invalid cells.",
    "extrema_index": "Return the first row attaining the finite extremum or minus one for an invalid cell.",
    "extrema_valid": "Flag cells containing a finite candidate for the selected minimum or maximum.",
    "extrema_tie_count": "Count the members tied for the selected finite extremum in each cell.",
    "extrema_value": "Measure the smallest or largest finite particle value in each cell.",
    "extrema_sample": "Sample a companion field or vector component on the particle that attained the extremum.",
    "deposit_values": "Deposit a particle field onto the grid as cell sums or weighted means.",
    "deposit_weight": "Accumulate the deposited weight that normalizes a weighted mean in each cell.",
    "deposit_density": "Divide the deposited field sum by each cell's physical measure.",
    "deposit_cell_measure": "Return each deposition cell's physical measure for converting totals to densities.",
    "column_density": "Sum projected species number columns across all temperature phases in inverse square centimetres.",
    "phase_column": "Measure the projected species number column contributed by one temperature phase.",
    "pixel_area": "Return the physical area of each projected gas pixel in square kpc.",
    "optical_depth": "Integrate the Thomson scattering optical depth of the projected gas.",
    "compton_y": "Measure the thermal Sunyaev-Zeldovich Compton y parameter from projected electron pressure.",
    "ksz_delta_t_over_t": "Estimate the fractional temperature shift from the kinetic Sunyaev-Zeldovich effect.",
    "xray_luminosity": "Sum the source-frame X-ray power emitted by gas in each projected pixel.",
    "xray_surface_brightness": "Divide source-frame X-ray luminosity by four pi times the physical pixel area.",
    "gas_mass": "Sum gas mass in each projected bin of the star formation measurement.",
    "gas_surface_density": "Divide gas mass by projected bin area in solar masses per square parsec.",
    "sfr": "Estimate the recent star formation rate from stellar birth mass within a specified time window.",
    "sfr_surface_density": "Divide the recent stellar birth rate by the projected area of each bin.",
    "depletion_time": "Divide gas mass by the recent stellar birth rate to estimate depletion time in Gyr.",
    "gas_sfr": "Sum instantaneous star formation rates from the supplied gas field in each projected bin.",
    "gas_sfr_surface_density": "Divide the instantaneous gas star formation rate by the projected area of each bin.",
    "gas_depletion_time": "Divide gas mass by the instantaneous gas star formation rate to estimate depletion time in Gyr.",
    "jeans_count": "Count the gas elements sampled for the Jeans analysis in each radial bin.",
    "jeans_gas_mass": "Sum the gas mass used to weight Jeans measurements in each radial bin.",
    "jeans_length": "Mass-average the local Jeans lengths of gas elements in each radial bin.",
    "jeans_mass": "Mass-average the local Jeans masses of gas elements in each radial bin.",
    "jeans_length_ratio": "Mass-average each gas element's Jeans length divided by its resolution length.",
    "jeans_mass_ratio": "Mass-average each gas element's Jeans mass divided by its resolution mass.",
    "jeans_unresolved_mass_fraction": "Measure the fraction of gas mass failing either the length or mass resolution criterion.",
    "lensing_annular_mass": "Sum the projected lens mass assigned to each annulus.",
    "lensing_enclosed_mass": "Accumulate projected mass through each outer edge, including mass inside the innermost boundary.",
    "lensing_sigma": "Measure the projected surface density in each annulus after subtracting the supplied background.",
    "lensing_mean_sigma": "Measure background-subtracted mean surface density within each annulus's outer edge.",
    "delta_sigma": "Subtract the annular surface density from the mean surface density inside its outer edge.",
    "lensing_kappa": "Compute convergence by dividing background-subtracted annular density by the critical surface density.",
    "lensing_tangential_shear": "Divide excess surface density by the critical surface density to estimate tangential shear.",
    "los_count": "Count tracers in each projected pixel, including those with zero weight.",
    "los_weight": "Sum the tracer weights used for line-of-sight velocity moments in each pixel.",
    "los_velocity": "Measure the weighted mean line-of-sight velocity relative to the specified systemic velocity.",
    "los_dispersion": "Measure weighted line-of-sight velocity dispersion about the mean in each pixel.",
    "los_v_rms": "Combine the mean line-of-sight velocity and its dispersion in quadrature.",
    "photometry_band": "Compute a stellar magnitude or the colour difference between consecutive bands in each radial bin.",
    "spectroscopy_count": "Count gas elements in the selected temperature interval in each projected pixel.",
    "spectroscopy_mass": "Sum the mass of temperature-selected gas in each projected pixel.",
    "spectroscopy_mass_weighted_temperature": "Average the selected gas temperature in each pixel using gas masses as weights.",
    "spectroscopy_emission_measure": "Integrate electron density times hydrogen density over temperature-selected gas in each pixel.",
    "spectroscopy_emission_weighted_temperature": "Average projected gas temperatures using emission measure as the weight.",
    "spectroscopy_spectroscopic_weight": "Sum electron density squared times gas volume divided by (kT)^(3/4) in each pixel.",
    "spectroscopy_spectroscopic_temperature": "Average gas temperatures using spectroscopic weights proportional to electron density squared times volume divided by (kT)^(3/4).",
    "spectroscopy_xray_luminosity": "Sum X-ray luminosity from gas in the selected temperature interval in each pixel.",
    "spectroscopy_xray_temperature": "Average the selected gas temperatures using the supplied X-ray band's luminosity as weight.",
    "spectroscopy_velocity": "Measure the mean line-of-sight gas velocity weighted by emission measure or X-ray luminosity.",
    "spectroscopy_dispersion": "Measure the line-of-sight velocity spread of gas weighted by emission measure or X-ray luminosity.",
    "spin_angle_deg": "Measure the angle in degrees between each bin's angular momentum and the reference direction.",
    "spin_count": "Count selected particles contributing to the angular momentum profile in each radial bin.",
    "spin_mass": "Sum the particle mass used to normalize specific angular momentum in each radial bin.",
    "spin_retrograde_fraction": "Measure the mass fraction whose angular momentum projects negatively onto the reference direction.",
}


def _derived_summary(name: str) -> str:
    if match := re.fullmatch(r"(A|angle|phase|pattern_speed)([1-6])", name):
        return _HARMONICS[match[1]].format(mode=f"m={match[2]}")
    if name in ("fourier_amplitude", "fourier_angle", "fourier_phase", "fourier_pattern_speed"):
        field = name.removeprefix("fourier_")
        return _HARMONICS["A" if field == "amplitude" else field].format(mode="selected")
    if match := re.fullmatch(r"spin_(specific_)?angular_momentum_([xyz])", name):
        quantity = "specific angular momentum" if match[1] else "total angular momentum"
        return f"Measure the {match[2]} component of {quantity} in each radial bin in the current frame."
    return _DERIVED.get(name, f"Request the {name} column on a compatible bin grid.")


def registration_summary(group: str, name: str, metadata: object, nodes: dict, aliases: dict) -> str:
    """Return one English sentence, failing the build if a registration has no description."""
    if group == "derived":
        return _derived_summary(name)
    if group == "statistics" and isinstance(metadata, dict) and "percentile" in metadata:
        level = metadata["percentile"]
        if metadata["method"] == "inverted_cdf":
            return f"Select the first sample reaching {level:g}% of cumulative weight in each bin."
        return f"Interpolate the percentile at {level:g}% in each bin using the legacy weighting convention."
    if group in ("posts", "query_factories") and isinstance(metadata, dict):
        descriptions = _POSTS if group == "posts" else _FACTORIES
        if name in descriptions:
            return descriptions[name]
        owner = (
            metadata["implementation"]
            if group == "posts"
            else "pynbodyext.calculate.bins.science.ScienceQueries." + name
        )
        summary = nodes.get(aliases.get(owner), {}).get("summary")
        if summary:
            return summary
        if group == "posts":
            return f"Apply the {name} operation to its declared input value."
        return f"Construct a bin query using the {name} factory."
    return _GROUPS[group][name]
