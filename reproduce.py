"""Replay the paired finite element experiment. Writes no files."""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.linalg import solve, svd, eigvalsh
from elasticity import Elasticity, centred_symmetric, group


def inputs():
    path = Path(__file__).resolve().with_name("fields.npz")
    expected = "ebf78566fc6cad8a3b126b3e7897a3b24166fab61ab714382d760272087ad346"
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("The paired input file differs from the archived data")
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def split(data, name):
    return tuple(data[name + "_" + k] for k in ("x", "co", "fine", "id", "step"))


def augment(x, permutations):
    return np.hstack([x[p] for p in permutations])


def basis(x, fine, coarse, permutations):
    X, Y, D = [augment(v, permutations) for v in (x, fine, coarse - fine)]
    u, s, vt = svd(X, full_matrices=False)
    keep = s > 1.e-10 * s[0]
    u = u[:, keep]
    inv = vt[keep].T / s[keep]
    return X, D, u, Y @ inv, D @ inv


def row_fit(model, i, r2, X, D, sc):
    """r2 holds the squared centre distances from target i."""
    if model.startswith("local"):
        radius = float(model.split()[1])
        ix = r2 <= radius**2
        features = X[ix]
        gram = features @ features.T
        reg = 1.e-5 * np.trace(gram) / len(gram)
        row = np.zeros(len(X))
        row[ix] = solve(gram + reg * np.eye(len(gram)), features @ D[i],
                        assume_a="pos")
        return row

    # Form W_i X without constructing a separate dense W_i for every row.
    WX = (1. + r2[:, None])**-4 * X
    if model in ("proposed", "far field"):
        near = r2 <= 2.5**2
        G = sc[near].copy()
        G[np.arange(len(G)), np.flatnonzero(near)] = 0
        G /= np.maximum(1.e-12, np.linalg.norm(G, axis=1, keepdims=True))
        if model == "far field":
            G[:, near] = 0
        WX += G.T @ ((1. + r2[near, None])**-3 * (G @ X))
    elif model != "distance only":
        raise ValueError(model)
    gram = X.T @ WX
    reg = 1.e-8 * np.trace(gram) / len(gram)
    return WX @ solve(gram + reg * np.eye(len(gram)), D[i], assume_a="pos")


def fit(model, mask, sc, permutations, factors):
    X, D, U, _, F = factors
    xyz = np.argwhere(mask)
    raw = np.zeros_like(sc)
    count = np.zeros(len(sc))
    for i in np.unique(permutations.min(0)):
        r2 = ((xyz - xyz[i])**2).sum(1)
        row = row_fit(model, i, r2, X, D, sc)
        for perm in permutations:
            j = np.argmax(perm == i)
            raw[j] += row[perm]
            count[j] += 1
    L = centred_symmetric(raw / count[:, None])
    A = F @ U.T
    Q = np.eye(len(U)) - U @ U.T
    H = centred_symmetric(A + A.T @ Q + Q @ L @ Q)
    np.testing.assert_allclose(H @ X, D, atol=1.e-8)
    np.testing.assert_allclose(H.sum(0), 0., atol=1.e-8)
    return L, A + L @ Q, H


def macro(v, ids):
    return np.mean([v[ids == k].mean() for k in np.unique(ids)])


def norm(x):
    return np.linalg.norm(x, axis=0)


def report(name, pred, test):
    x, _, fine, ids, _ = test
    rel = norm(pred - fine) / norm(fine)
    work = abs((x * pred).sum(0) / (x * fine).sum(0) - 1.)
    k = int(np.ceil(.1 * len(x)))
    top = lambda a: np.argpartition(-abs(a), k - 1, axis=0)[:k].T
    hit = np.array([len(set(p) & set(t))/k for p, t in zip(top(pred), top(fine))])
    print(f"{name:21s} {100*macro(rel, ids):10.6f}  "
          f"{100*macro(work, ids):10.6f}  {100*macro(hit, ids):10.6f}")
    return rel


def project(pred, x, U, B):
    return pred + U @ (B.T @ x - U.T @ pred)


def precision(pred, test, U, B):
    x, _, fine, ids, _ = test
    print("Digits   Full error (%)    Guarded error (%)    Active fields")
    for digits in range(2, 8):
        rounded = B.round(digits)
        diff = rounded - B
        n = diff.shape[1] - 1
        eta = np.sqrt(eigvalsh(diff.T @ diff, subset_by_index=[n, n])[0])
        delta = eta * norm(x)
        v = rounded.T @ x - U.T @ pred
        alpha = np.maximum(0., 1. - delta / np.maximum(norm(v), 1.e-16))
        full = pred + U @ v
        safe = pred + U @ (alpha * v)
        lower = np.maximum(0., norm(v) - delta)**2
        gain = norm(pred - fine)**2 - norm(safe - fine)**2
        if np.min((gain - lower) / norm(fine)**2) < -1.e-10:
            raise AssertionError("Bounded projection failed")
        metric = lambda p: 100 * macro(norm(p - fine) / norm(fine), ids)
        print(f"{digits:5d}    {metric(full):13.6f}    {metric(safe):17.6f}    "
              f"{(alpha > 0).sum():13d}")


def verify(mask, coarse, cal, test, H):
    """Use a new factorization and one solve per reference, then check all columns."""
    refined = Elasticity(mask, refinement=2)
    for model, idx in [(coarse, 1), (refined, 2)]:
        worst = max(np.linalg.norm(model.response(load) - target) /
                    np.linalg.norm(target) for case in (cal, test)
                    for load, target in zip(case[0].T, case[idx].T))
        print(f"Refinement {model.r}, maximum relative difference {worst:.3e}")
        if worst > 1.e-8:
            raise AssertionError("FEM reference mismatch")
    fine_response = refined.operator()
    error = coarse.operator() - H - fine_response
    relative = np.linalg.norm(error) / np.linalg.norm(fine_response)
    print(f"Relative Frobenius error {relative:.9f}")
    np.testing.assert_allclose(relative, 0.00043288138, atol=1.e-8)


def annular(base_mask, cal, test):
    """Recalibrate on the cylindrical shell and solve all 125 evaluation loads."""
    _, y, x = np.indices(base_mask.shape)
    mask = base_mask & (np.hypot(y - 5.5, x - 5.5) >= 2.)
    g = group(mask)
    coarse = Elasticity(mask, nu=.30)
    fine = Elasticity(mask, refinement=2, nu=.30)
    sc = coarse.operator()

    def recompute(data):
        # A constant removed before the restriction cancels upon recentring.
        X = data[0][mask[base_mask]]
        X = X - X.mean(0, keepdims=True)
        C = np.column_stack([coarse.response(load) for load in X.T])
        Y = np.column_stack([fine.response(load) for load in X.T])
        np.testing.assert_allclose(sc @ X, C, atol=1.e-8)
        return X, C, Y, data[3], data[4]

    x, c, f, _, _ = recompute(cal)
    factors = basis(x, f, c, g)
    held = recompute(test)
    print("Annular geometry at Poisson ratio 0.30")
    print("Method                   E2 (%)      Work (%)   Overlap (%)")
    for model, value in (("local 3.5", .701989976), ("proposed", .103376775)):
        H = fit(model, mask, sc, g, factors)[2]
        errors = report(model, held[1] - H @ held[0], held)
        np.testing.assert_allclose(100 * macro(errors, held[3]), value, atol=1.e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-fem", action="store_true",
                        help="Resolve 157 coarse and refined pairs and the full fine operator")
    parser.add_argument("--folds", action="store_true", help="Repeat grouped calibration")
    parser.add_argument("--annular", action="store_true",
                        help="Recompute the 32+125 pairs on the annulus and recalibrate")
    args = parser.parse_args()
    a = inputs()
    mask, frozen = a["mask"], a["frozen_cnn"]
    cal, test = split(a, "cal"), split(a, "test")
    x, c, f, ids, _ = test
    if set(cal[3]) & set(ids):
        raise AssertionError("Overlapping specimen IDs")
    g = group(mask)
    coarse = Elasticity(mask)
    sc = coarse.operator()
    np.testing.assert_allclose(sc @ cal[0], cal[1], atol=1.e-9)
    factors = basis(cal[0], cal[2], cal[1], g)
    U, B = factors[2:4]
    print(f"{len(cal[3])} calibration loads, rank {U.shape[1]}, {len(ids)} test loads")
    print("Method                   E2 (%)      Work (%)   Overlap (%)")
    report("coarse FEM", c, test)
    models = ("local 2.5", "local 3.5", "distance only", "far field", "proposed")
    estimates = {}
    for name in models:
        prior, one, H = fit(name, mask, sc, g, factors)
        estimates[name] = c - H @ x
        if name == "proposed":
            report("prior", c - prior @ x, test)
            report("one-sided", c - one @ x, test)
            np.testing.assert_allclose(project(c - one @ x, x, U, B),
                                       estimates[name], atol=1.e-9)
        report(name, estimates[name], test)
    local, proposed = estimates["local 3.5"], estimates["proposed"]
    for pred, value in [(local, .565143733), (proposed, .074130651)]:
        np.testing.assert_allclose(100 * macro(norm(pred - f)/norm(f), ids),
                                   value, atol=1.e-6)
    corrected = project(frozen, x, U, B)
    report("frozen CNN", frozen, test)
    report("corrected CNN", corrected, test)
    np.testing.assert_allclose(norm(frozen - f)**2 - norm(corrected - f)**2,
                               norm(corrected - frozen)**2, atol=1.e-10)
    for ref, pred in ((local, proposed), (frozen, corrected)):
        wins = np.count_nonzero(norm(pred - f) < norm(ref - f))
        worse = np.count_nonzero(abs(pred - f) > abs(ref - f))
        print(f"Reduced field errors {wins}/{len(ids)}, larger cell errors {worse}/{f.size}")
    rng = np.random.default_rng(3813)
    for label in ("local 2.5", "local 3.5", "distance only", "far field"):
        diff = (norm(estimates[label] - f) - norm(proposed - f)) / norm(f)
        by_core = np.array([100 * diff[ids == k].mean() for k in np.unique(ids)])
        sample = rng.choice(by_core, size=(50000, len(by_core))).mean(axis=1)
        print(f"{label} minus proposed, 95% descriptive interval (percentage points):",
              np.quantile(sample, [.025, .975]))
    precision(frozen, test, U, B)
    if args.verify_fem:
        verify(mask, coarse, cal, test, H)
    if args.folds:
        split_id = np.unique(cal[3], return_inverse=True)[1] % 4
        for k in range(4):
            train = [t[..., split_id != k] for t in cal]
            hold = [t[..., split_id == k] for t in cal]
            basis_k = basis(train[0], train[2], train[1], g)
            print(f"Fold {k+1}", sorted(set(map(str, hold[3]))))
            for name in models[1:]:
                matrix = fit(name, mask, sc, g, basis_k)[2]
                report(name, hold[1] - matrix @ hold[0], hold)
    if args.annular:
        annular(mask, cal, test)
    print("Checks passed.")


if __name__ == "__main__":
    main()
