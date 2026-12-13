"""Paired power plant splits, held-out entropy and estimator timings."""

from time import perf_counter

import numpy as np
from mine_synthetic import fit_mine
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KernelDensity
from threadpoolctl import threadpool_limits


def partitions(data, groups, seed):
    """Assign each distinct feature vector to exactly one of three partitions."""
    split_rng, *permutations = np.random.SeedSequence(seed).spawn(4)
    ids = np.random.default_rng(split_rng).permutation(np.unique(groups))
    blocks = np.split(ids, [int(0.6 * len(ids)), int(0.8 * len(ids))])
    original = [data[np.isin(groups, block)] for block in blocks]
    shuffled = [part.copy() for part in original]
    for part, rng in zip(shuffled, permutations):
        np.random.default_rng(rng).shuffle(part[:, -1])
    return original, shuffled


def target_entropy(train, valid, test):
    """Select a Gaussian kernel width by validation likelihood, in MW."""
    widths = np.geomspace(0.1, 5.0, 17)
    kde = KernelDensity(kernel="gaussian", rtol=1e-8)
    scores = []
    for width in widths:
        kde.set_params(bandwidth=width).fit(train[:, -1:])
        scores.append(kde.score(valid[:, -1:]))
    width = widths[np.argmax(scores)]
    kde.set_params(bandwidth=width).fit(train[:, -1:])
    return -kde.score_samples(test[:, -1:]).mean(), width


@threadpool_limits.wrap(limits=1)
def evaluate(data, groups, seed):
    """Run both conditions with the same rows, marginal density and model seeds."""
    original, shuffled = partitions(data, groups, seed)
    start = perf_counter()
    entropy, width = target_entropy(*original)
    kde_s = perf_counter() - start

    results = []
    for condition, (train, valid, test) in zip(
        ("Original", "Shuffled"), (original, shuffled)
    ):
        row = dict(
            seed=seed,
            condition=condition,
            n_train=len(train),
            n_valid=len(valid),
            n_test=len(test),
            bandwidth_MW=width,
            entropy=entropy,
            kde_s=kde_s,
        )
        for name, model in [
            ("linear", LinearRegression()),
            (
                "boost",
                HistGradientBoostingRegressor(
                    max_iter=200,
                    learning_rate=0.1,
                    early_stopping=False,
                    random_state=seed,
                ),
            ),
        ]:
            start = perf_counter()
            model.fit(train[:, :-1], train[:, -1])
            mse = np.mean((test[:, -1] - model.predict(test[:, :-1])) ** 2)
            row[name] = entropy - 0.5 * np.log(2 * np.pi * np.e * mse)
            row[name + "_mse"] = mse
            row[name + "_s"] = perf_counter() - start

        # Invert mutinfo's seeded internal split to keep duplicate groups intact.
        pool = np.empty((len(train) + len(valid), data.shape[1]))
        i, j = train_test_split(
            np.arange(len(pool)), test_size=len(valid), random_state=seed
        )
        pool[i], pool[j] = train, valid
        start = perf_counter()
        row["mine"], row["validation"], _, _ = fit_mine(pool, train, test, seed)
        row["mine_s"] = perf_counter() - start
        results.append(row)
    return results
