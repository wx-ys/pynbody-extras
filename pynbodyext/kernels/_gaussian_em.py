"""Full-covariance Gaussian EM with reusable first and second moments."""

from typing import Any

import numpy as np


def _initialize(
    x: np.ndarray, w: np.ndarray, k: int, rng: np.random.Generator, reg: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted distance seeding followed by hard refinement on a bounded subset."""
    if len(x) > 4096 and k < 4096:
        rows = rng.choice(len(x), 4096, replace=False)
        x, w = x[rows], w[rows]
    means = np.empty((k, x.shape[1]))
    distance = np.full(len(x), np.inf)
    chance = w / w.sum()
    for i in range(k):
        means[i] = x[rng.choice(len(x), p=chance)]
        delta = x - means[i]
        distance = np.minimum(distance, np.einsum("nd,nd->n", delta, delta))
        probability = w * distance
        if not probability.sum():
            means[i + 1 :] = means[i]
            break
        chance = probability / probability.sum()
    for _ in range(6):
        dist2 = (means**2).sum(axis=1)[:, None] - 2 * np.einsum("kd,nd->kn", means, x)
        labels = dist2.argmin(axis=0)
        counts = np.bincount(labels, w, minlength=k)
        used = counts > 0
        for d in range(x.shape[1]):
            means[used, d] = np.bincount(labels, w * x[:, d], minlength=k)[used] / counts[used]
    cov = np.empty((k, x.shape[1], x.shape[1]))
    for i in range(k):
        rows_i = labels == i
        delta = x[rows_i] - means[i]
        cov[i] = ((delta.T * w[rows_i]) @ delta) / max(counts[i], np.finfo(float).tiny)
    cov += reg * np.eye(x.shape[1])
    counts = np.maximum(counts, np.finfo(float).eps)
    return counts / counts.sum(), means, cov


def _densities(
    x: np.ndarray, means: np.ndarray, precision: np.ndarray, constant: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate log densities around the current centres and normalize by log-sum-exp."""
    logp = np.empty((len(means), len(x)))
    for i, mu in enumerate(means):
        delta = x - mu
        q = np.einsum("nd,de->ne", delta, precision[i])
        logp[i] = constant[i] - 0.5 * np.einsum("nd,nd->n", delta, q)
    return _normalize(logp)


def _normalize(logp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert log joint densities to responsibilities and log evidence per point."""
    offset = logp.max(axis=0)
    logp -= offset
    np.exp(logp, out=logp)
    norm = logp.sum(axis=0)
    logp /= norm
    return logp, offset + np.log(norm)


def _parameters(prior: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    chol = np.linalg.cholesky(cov)
    logdet = np.log(chol.diagonal(axis1=1, axis2=2)).sum(axis=1)
    return np.linalg.inv(cov), np.log(prior) - logdet - 0.5 * cov.shape[1] * np.log(2 * np.pi)


def design(x: np.ndarray, regularization: float) -> np.ndarray | None:
    """Cache one row per independent first or second moment plus a constant.

    The EM updates and the Gaussian exponent need precisely the same
    monomials. Use the centred algorithm for ill-scaled coordinates where
    the subtraction of second moments might overwhelm the variance floor.
    """
    if np.max(np.abs(x)) ** 2 * np.finfo(float).eps * 1.0e5 > regularization:
        return None
    d = x.shape[1]
    table = np.empty((1 + d + d * (d + 1) // 2, len(x)))
    table[0] = 1.0
    table[1 : d + 1] = x.T
    for out, i, j in zip(table[d + 1 :], *np.triu_indices(d), strict=True):
        np.multiply(x[:, i], x[:, j], out=out)
    return table


def _moment_step(
    table: np.ndarray, w: np.ndarray, mu: np.ndarray, precision: np.ndarray, constant: np.ndarray, batch: int
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Expand -0.5 (x-mu)^T P (x-mu), counting each diagonal product once."""
    k, d = mu.shape
    a, b = np.triu_indices(d)
    linear = np.einsum("ki,kij->kj", mu, precision)
    offset = constant - 0.5 * np.einsum("ki,ki->k", mu, linear)
    coeff = np.column_stack((offset, linear, -np.where(a == b, 0.5, 1.0) * precision[:, a, b]))
    moments = np.zeros_like(coeff)
    score = 0.0
    for start in range(0, len(w), batch):
        sl = slice(start, start + batch)
        block = table[:, sl]
        p, density = _normalize(coeff @ block)
        score += float(np.sum(w[sl] * density))
        p *= w[sl]
        moments += p @ block.T
    count = np.maximum(moments[:, 0], np.finfo(float).eps)
    moments /= count[:, None]
    centers = moments[:, 1 : d + 1]
    cov = np.empty((k, d, d))
    cov[:, a, b] = cov[:, b, a] = moments[:, d + 1 :] - centers[:, a] * centers[:, b]
    return score, count, centers, cov


def _centered_step(
    x: np.ndarray, w: np.ndarray, mu: np.ndarray, precision: np.ndarray, constant: np.ndarray, batch: int
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Accumulate component statistics around the previous centres for wide dynamic ranges."""
    count = np.zeros(len(mu))
    first = np.zeros_like(mu)
    second = np.zeros_like(precision)
    score = 0.0
    for start in range(0, len(x), batch):
        sl = slice(start, start + batch)
        p, density = _densities(x[sl], mu, precision, constant)
        score += float(np.sum(w[sl] * density))
        p *= w[sl]
        count += p.sum(axis=1)
        for i, center in enumerate(mu):
            delta = x[sl] - center
            weighted = delta.T * p[i]
            first[i] += weighted.sum(axis=1)
            second[i] += weighted @ delta
    count = np.maximum(count, np.finfo(float).eps)
    shift = first / count[:, None]
    cov = second / count[:, None, None] - np.einsum("ki,kj->kij", shift, shift)
    return score, count, mu + shift, 0.5 * (cov + cov.swapaxes(1, 2))


def fit(
    x: np.ndarray, w: np.ndarray, table: np.ndarray | None, k: int, rng: np.random.Generator, config: dict[str, Any]
) -> dict[str, Any]:
    """Fit one full-covariance mixture, scoring the actual returned parameters."""
    reg = config["regularization"]
    batch = config["batch_size"]
    prior, mu, cov = _initialize(x, w, k, rng, reg)
    previous = -np.inf
    n = w.sum()
    floor = reg * np.eye(x.shape[1])
    for step in range(config["max_iter"] + 1):
        precision, constant = _parameters(prior, cov)
        if table is None:
            score, count, centers, scatter = _centered_step(x, w, mu, precision, constant, batch)
        else:
            score, count, centers, scatter = _moment_step(table, w, mu, precision, constant, batch)
        score /= n
        converged = abs(score - previous) <= config["tolerance"]
        if converged or step == config["max_iter"]:
            break
        previous = score
        prior = count / count.sum()
        mu, cov = centers, scatter + floor
    return {
        "priors": prior,
        "means": mu,
        "covariance": cov,
        "log_likelihood": score,
        "converged": bool(converged),
        "iterations": step,
    }


def posterior(x: np.ndarray, model: dict[str, Any], batch: int) -> np.ndarray:
    """Predict in bounded groups, always using centred Gaussian densities."""
    precision, constant = _parameters(model["priors"], model["covariance"])
    out = np.empty((len(x), len(constant)))
    for start in range(0, len(x), batch):
        sl = slice(start, start + batch)
        out[sl] = _densities(x[sl], model["means"], precision, constant)[0].T
    return out
