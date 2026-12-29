"""Selection, numerical and statistical controls for stellar decomposition."""

import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from stellar_helpers import field, measured, planted, tracers

from pynbodyext.kernels import _gaussian_em, _stellar_classification
from pynbodyext.kernels._stellar_histograms import _split
from pynbodyext.kernels._stellar_mixture import mixture_options
from pynbodyext.properties import StellarDecomposition, StellarKinematics


def test_signed_cut_names_strict_boundaries_and_missing_rows():
    f = measured([-1.0, -0.7, 0.7, 1.0, 0.81, 0.1], mass=[1.0, 2.0, 3.0, 4.0, 0.0, 6.0])
    f.valid[-1] = False
    c = f.decompose("circularity", weight="mass")
    assert c.names == ("spheroid", "disk", "counter_disk")
    assert c.labels.tolist() == [2, 0, 0, 1, -1, -1]
    assert c.status.tolist() == [0, 0, 0, 0, 2, 1]
    np.testing.assert_equal(c.probabilities.sum(axis=1), [1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    assert np.isnan(c.entropy[-2:]).all()
    assert {k: float(v) for k, v in c.masses().items()} == {
        "spheroid": 5,
        "disk": 4,
        "counter_disk": 1,
        "unclassified": 6,
    }


def test_mirror_and_joint_mirror_use_different_cells_and_exact_quotas():
    f = measured(
        [-0.21, -0.21, 0.21, 0.21, 0.21, 0.21, -0.43, 0.8, 0.0], [-0.8, -0.8, -0.8, -0.2, -0.2, -0.2, -0.3, -0.4, -0.5]
    )
    a = f.decompose("abadi")
    b = f.decompose("jehistogram")
    np.testing.assert_allclose(a.probabilities[2:6, 0], 0.5)
    assert (a.labels[2:6] == 0).sum() == 2
    assert a.masses()["spheroid"] == pytest.approx(6.0)
    assert b.masses()["spheroid"] == pytest.approx(5.0)
    assert b.model["unmatched_weight"] == pytest.approx(2.0)
    assert b.labels.tolist() == [0, 0, 0, 1, 1, 1, 0, 1, 0]
    assert b.settings["energy_bins"] == 20 and b.settings["circularity_bins"] == 100
    low = f.decompose("abadi", min_probability=0.6)
    np.testing.assert_array_equal(low.labels[2:6], -1)
    np.testing.assert_allclose(low.entropy[2:6], np.log(2))
    assert low.masses()["unclassified"] == pytest.approx(4.0)
    assert low.masses(soft=True)["unclassified"] == 0


def test_weighted_mirror_expectation_conserves_mass_and_is_stable_under_row_permutation():
    s = tracers([-0.32] * 6 + [0.32] * 26)
    s["mass"][:] = np.arange(1, 33)
    plan = StellarKinematics(field(), axis=(0, 0, 1))
    result = plan(s).decompose("abadi", weight="mass")
    assert result.masses(soft=True)["spheroid"] == pytest.approx(42.0)
    order = np.random.default_rng(10).permutation(len(s))
    other = plan(s[order]).decompose("abadi", weight="mass")
    np.testing.assert_array_equal(other.labels, result.labels[order])
    assert abs(float(result.masses()["spheroid"]) - 42) <= 32.0
    draws = np.array([result.features.decompose("abadi", weight="mass", seed=i).labels for i in range(300)])
    np.testing.assert_allclose((draws[:, 6:] == 0).mean(), 21 / (528 - 21), atol=0.006)


def test_zana_both_regions_strict_thin_disk_and_missing_valley():
    f = measured([-0.21, 0.21, 0.7, 0.75] * 2, [-0.75] * 4 + [-0.5] * 4)
    c = f.decompose("zana", energy_cut=-0.75)
    assert c.labels.tolist() == [0, 0, 3, 2, 1, 1, 4, 2]
    assert "no_energy_split" not in c.warnings
    c = f.decompose("zana")
    assert "no_energy_split" in c.warnings
    assert c.masses()["halo"] == 0.0 and c.masses()["thick_disk"] == 0.0
    rng = np.random.default_rng(137)
    energy = np.r_[rng.normal(-0.75, 0.095, 30000), rng.normal(-0.32, 0.08, 35000)]
    cut, trace = _split(energy)
    assert len(trace) > 1 and -0.6 < cut < -0.45


def test_full_covariance_mixture_posterior_matches_an_independent_normal_density():
    f, x, means = planted()
    result = f.decompose(n_components=5, counter_cut=-0.5, seed=9, restarts=2, batch_size=59)
    m = result.model
    assert m["converged"] and m["n_components"] == 5
    np.testing.assert_allclose(m["centers"], means, atol=0.005)
    assert (m["covariance"][:, 0, 1] > 0).all()
    logp = np.stack(
        [
            np.log(p) + multivariate_normal.logpdf(x, mu, cov)
            for p, mu, cov in zip(m["priors"], m["means"], m["covariance"], strict=True)
        ],
        axis=1,
    )
    ref = logsumexp(logp, axis=1)
    np.testing.assert_allclose(result.cluster_probabilities, np.exp(logp - ref[:, None]), atol=2e-13)
    assert m["log_likelihood"] == pytest.approx(ref.mean(), abs=1e-10)
    np.testing.assert_array_equal(result.labels, np.repeat([4, 0, 1, 2, 3], len(x) // 5))
    assert np.all(result.assigned_probability > 0.99)
    assert not any("bar" in name for name in result.names)


def test_modified_bic_and_default_du_grouping_against_the_equations():
    f, x, _ = planted(80)
    result = f.decompose(seed=3)
    search = result.search
    n = len(x)
    np.testing.assert_array_equal(search["sizes"], np.arange(2, 16))
    per_star = -2 * search["log_likelihood"] + 10 * np.arange(2, 16) * np.log(n) / n
    np.testing.assert_allclose(search["bic_per_particle"], per_star)
    np.testing.assert_allclose(search["bic"], n * per_star - np.log(n))
    delta = per_star - per_star[9:14].mean()
    np.testing.assert_allclose(search["delta_bic"], delta)
    best = np.flatnonzero(delta < 0.1)[0] + 2
    assert result.model["n_components"] == best
    assert best == 5
    # In the unextended Du scheme the weakly bound retrograde group enters the halo.
    np.testing.assert_array_equal(result.labels, np.repeat([1, 0, 1, 2, 3], 80))
    assert result.names == ("bulge", "halo", "warm_disk", "cold_disk")


def test_fixed_count_replays_selected_candidate_despite_subsampling_and_multiple_starts():
    f, x, _ = planted(75)
    f.epsilon[:] = np.random.default_rng(174).normal(0.3, 0.3, len(x))
    auto = f.decompose(seed=97, restarts=3, fit_limit=260, criterion="bic", max_components=6)
    k = auto.model["n_components"]
    fixed = f.decompose(seed=97, restarts=3, fit_limit=260, n_components=k)
    np.testing.assert_array_equal(auto.search["fit_ids"], fixed.search["fit_ids"])
    np.testing.assert_array_equal(auto.probabilities, fixed.probabilities)
    np.testing.assert_array_equal(auto.search["restart_agreement"], fixed.search["restart_agreement"])
    np.testing.assert_array_equal(auto.search["restart_disagreement"], fixed.search["restart_disagreement"])
    np.testing.assert_allclose(auto.search["log_likelihood"], auto.search["restart_scores"].max(axis=1))
    np.testing.assert_array_equal(auto.search["selected_restarts"], auto.search["restart_scores"].argmax(axis=1))
    single = f.decompose(seed=97, fit_limit=260, n_components=k, restarts=1)
    assert single.search["restart_agreement"] is None
    assert single.search["restart_disagreement"] is None
    assert single.model["log_likelihood"] == auto.search["restart_scores"][k - 1, 0]


def test_initialization_sensitivity_uses_physical_labels_on_all_eligible_rows_before_rejection(monkeypatch):
    rng = np.random.default_rng(4)
    x = np.column_stack((rng.normal(0.53, 0.245, 300), rng.uniform(-0.9, -0.5, 300), rng.uniform(0.01, 0.3, 300)))
    f = measured(*x.T)
    f.ids[:] = rng.permutation(f.ids)
    f.valid[5] = False
    w = np.ones(len(x))
    w[3] = 0
    eligible = f.valid & (w > 0)
    models = []
    fit = _stellar_classification.fit_mixture

    def capture(*args):
        starts, search = fit(*args)
        models.extend(starts)
        return starts, search

    monkeypatch.setattr(_stellar_classification, "fit_mixture", capture)
    c = f.decompose(n_components=3, weight=w, fit_limit=100, batch_size=19, min_probability=1.0)
    assert len(models) == 3 and "initialization_sensitive" in c.warnings
    assert (c.status == 3).any()
    winner = np.argmax([m["log_likelihood"] for m in models])
    assert winner == c.search["winner"]
    labels = []
    for m in models:
        density = np.zeros((eligible.sum(), len(c.names)))
        for p, mu, cov, group in zip(m["priors"], m["means"], m["covariance"], m["groups"], strict=True):
            density[:, group] += p * multivariate_normal.pdf(x[eligible][:, [0, 2, 1]], mu, cov)
        labels.append(density.argmax(axis=1))
    same = np.stack(labels) == labels[winner]
    assert np.isnan(c.search["restart_agreement"][~eligible]).all()
    np.testing.assert_allclose(c.search["restart_agreement"][eligible], same.mean(axis=0))
    np.testing.assert_allclose(c.search["restart_disagreement"], (~same).mean(axis=1))


def test_probability_is_summed_before_labeling_and_physical_components_can_be_absent():
    rng = np.random.default_rng(54)
    f = measured(rng.normal(0.93, 0.008, 600), rng.uniform(-0.8, -0.4, 600), rng.uniform(0.01, 0.08, 600))
    c = f.decompose(n_components=3, min_probability=0.999)
    assert c.cluster_probabilities.shape == (600, 3)
    assert (c.cluster_probabilities.max(axis=1) < 0.9).any()
    assert np.all(c.labels == 3)
    np.testing.assert_allclose(c.probabilities[:, 3], 1.0, atol=1e-14)
    assert c.masses()["bulge"] == c.masses()["halo"] == c.masses()["warm_disk"] == 0.0


def test_weights_rescaling_feature_subset_and_regularized_degenerate_sample():
    f = measured([0.01, 0.25, 0.55, 0.72, 0.94], [-0.9, -0.9, -0.8, -0.3, -0.3], mass=[1.0, 2.0, 3.0, 4.0, 5.0])
    a = f.decompose(n_components=1, weight="mass", columns=("epsilon",))
    b = f.decompose(n_components=1, weight=np.arange(1, 6) * 1.0e7, columns=("epsilon",))
    assert a.model["means"].shape == (1, 1)
    assert a.model["means"][0, 0] == pytest.approx(np.average(f.epsilon, weights=np.arange(1, 6)))
    assert a.search["effective_count"] == pytest.approx(225 / 55)
    np.testing.assert_allclose(a.model["centers"], b.model["centers"])
    c = measured([0.9] * 12).decompose()
    assert "limited_bic" in c.warnings and c.model["n_components"] == 1
    np.testing.assert_allclose(c.model["covariance"][0], 1e-6 * np.eye(3))
    small = measured([-0.4, 0.1, 0.9]).decompose()
    assert small.search["criterion"] == "limited_bic" and "sparse_cluster" in small.warnings


def test_subsample_order_and_unconverged_fit_are_auditable():
    f, x, _ = planted(100)
    # Deliberately overlap the clusters. Separated hard initial centres can already be optimal.
    f.epsilon[:] = np.random.default_rng(15).uniform(-0.9, 0.9, len(x))
    f.energy_fraction[:] = -0.6
    f.jp_over_jc[:] = 0.2
    a = f.decompose(n_components=4, fit_limit=160, max_iter=1, tolerance=1.0e-14)
    assert a.search["fit_count"] == 160 and len(a.probabilities) == 500
    assert "subsampled_fit" in a.warnings
    assert len(np.unique(a.search["fit_ids"])) == 160
    assert "not_converged" in a.warnings
    order = np.random.default_rng(111).permutation(len(x))
    for key in ("ids", "mass", "epsilon", "jp_over_jc", "energy_fraction"):
        f[key] = f[key][order]
    b = f.decompose(n_components=4, fit_limit=160, max_iter=1, tolerance=1.0e-14)
    np.testing.assert_array_equal(b.labels, a.labels[order])
    np.testing.assert_allclose(b.probabilities, a.probabilities[order])
    np.testing.assert_array_equal(b.search["fit_ids"], a.search["fit_ids"])


def test_extreme_ratios_are_retained_and_rejection_is_estimable():
    f = measured([-1.5, 0.75, 1.2, 0], polar=[0, 1.8, 0, 0])
    result = f.decompose("zana")
    assert result.labels.tolist() == [-1, -1, 2, 0]
    assert result.status.tolist() == [5, 5, 0, 0]
    assert result.masses(soft=True)["unclassified"] == 2
    assert "ratio_limit" in result.warnings and f.valid.all()
    assert f.decompose("zana", ratio_limit=None).labels.min() >= 0
    assert f.decompose("circularity", ratio_limit=1.5).status.tolist() == [5, 5, 0, 0]
    with pytest.raises(ValueError, match="ratio_limit"):
        f.decompose("gmm", ratio_limit=0)


@pytest.mark.parametrize("method", ["gmm", "circularity", "abadi", "jehistogram", "zana", "poles"])
def test_empty_and_invalid_have_no_implicit_components(method):
    f = measured([0.1, 0.9])
    f.valid[:] = False
    result = f.decompose(method)
    assert "no_eligible_stars" in result.warnings
    assert np.all(result.labels == -1) and np.all(result.probabilities == 0)
    assert result.masses(soft=True)["unclassified"] == 2
    empty = measured([]).decompose(method)
    assert len(empty.labels) == 0 and empty.masses()["unclassified"] == 0


@pytest.mark.parametrize(
    "method, options",
    [
        ("abadi", {"n_components": 3}),
        ("abadi", {"energy_bins": 3}),
        ("jehistogram", {"circularity_bins": 5}),
        ("zana", {"energy_cut": 0.8}),
        ("circularity", {"disk_cut": -1}),
        ("poles", {"cone_angle": 90}),
        ("poles", {"min_j": -1}),
        ("unknown", {}),
        ("gmm", {"regularization": 0}),
        ("gmm", {"min_probability": 2}),
        ("gmm", {"n_components": True}),
        ("gmm", {"columns": ("epsilon", "epsilon")}),
        ("gmm", {"cold_cut": 0.3}),
        ("gmm", {"max_components": 3}),
        ("gmm", {"seed": -1}),
        ("gmm", {"typo": 1}),
    ],
)
def test_method_specific_errors_precede_empty_fit(method, options):
    with pytest.raises(ValueError):
        measured([]).decompose(method, **options)


def test_invalid_weights_and_malformed_saved_coordinates_are_rejected():
    f = measured([0.1, 0.2])
    for weight in ([-1.0, 1.0], [1], [1.0, np.nan], "luminosity", [True, False]):
        with pytest.raises(ValueError):
            f.decompose(weight=weight)
    f.epsilon[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        f.decompose()
    with pytest.raises(ValueError, match="Unsupported"):
        StellarDecomposition("gmm", source=StellarKinematics(), model_options={"bad_cut": 0.8})


def test_poles_use_total_angular_momentum_and_a_floor_to_identify_radial_orbits():
    f = measured([0.3, -0.8, 0.0, 0.01, 0.0], polar=[0.1, 0.1, 0.5, 0, 0])
    r = f.decompose("poles")
    assert r.names == ("off_axis", "aligned", "opposite", "low_j")
    assert r.labels.tolist() == [1, 2, 0, 3, 3]
    assert f.decompose("poles", cone_angle="10 deg", min_j=0).labels.tolist() == [0, 2, 0, 1, 3]


def test_custom_membership_abstention_confidence_and_validation():
    f = measured([0.1, 0.5, -0.8, 0.2])
    f.valid[-1] = False
    p = np.array([[0.4, 0.6], [0.91, 0.09], [0, 0], [0, 0]], dtype=np.float32)
    r = f.with_membership(["outer", "inner"], p, rule="test-v1", min_probability=0.8)
    p[:] = 0
    assert r.settings == {"rule": "test-v1"}
    assert r.labels.tolist() == [-1, 0, -1, -1] and r.status.tolist() == [3, 0, 4, 1]
    assert r.masses(soft=True)["inner"] == pytest.approx(0.69)
    for names in [(), "one", ("",), ("a", "a"), ("unclassified",)]:
        with pytest.raises(ValueError):
            f.with_membership(names, p, rule="test")
    for bad in [np.ones((4, 2)), np.eye(2), p - 1, p + np.nan, p + [0, 1]]:
        with pytest.raises(ValueError):
            f.with_membership(("a", "b"), bad, rule="test")


@pytest.mark.parametrize("d", [1, 2, 3])
def test_weighted_em_cached_moments_match_centered_calculation(d):
    rng = np.random.default_rng(9155)
    x = rng.normal(size=(930, d)) * 0.29
    x[310:, 0] += 0.5
    w = rng.uniform(0.05, 2.0, len(x))
    config = mixture_options(3, batch_size=171)
    table = _gaussian_em.design(x, config["regularization"])
    assert table is not None and _gaussian_em.design(x * 1e5, config["regularization"]) is None
    fast, centered = (_gaussian_em.fit(x, w, design, 3, np.random.default_rng(923), config) for design in (table, None))
    for key in ("priors", "means", "covariance", "log_likelihood", "iterations"):
        np.testing.assert_allclose(fast[key], centered[key], rtol=1e-10, atol=1e-12)
