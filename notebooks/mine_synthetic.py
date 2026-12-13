"""Sample preparation and evaluation for the pinned mutinfo MINE estimator."""

import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from time import perf_counter

import numpy as np
import torch
from mutinfo.estimators.parametric.mine import MINE, GenericMLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from torchfd.loss import DonskerVaradhanLoss


def samples(benchmark, rho, seed):
    """Reproduce the paired draws and mutinfo's seeded train/validation split."""
    rng = np.random.default_rng(seed)
    x, eps = rng.standard_normal((2, 25_000))
    y = rho * x + np.sqrt(1 - rho**2) * eps
    u = x if benchmark == "Gaussian" else np.abs(x)
    pairs = np.column_stack((u, y))

    pool, test = pairs[:15_000], pairs[15_000:]
    train, _ = train_test_split(pool, test_size=5_000, random_state=seed)
    return pool, train, test


def fitted_mi(train, test):
    """Fit least squares with an intercept and use the known standard normal h(Y)."""
    a, b = np.linalg.lstsq(
        np.c_[train[:, 0], np.ones(len(train))], train[:, 1], rcond=None
    )[0]
    u_test, y_test = test.T
    return -0.5 * np.log(np.mean((y_test - a * u_test - b) ** 2))


def fit_mine(pool, train, test, seed):
    """Fit the pinned critic on a seeded split. The last column is the target."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    scaler = RobustScaler().fit(train)
    scaled = scaler.transform(pool)

    # The public factory hook gives access to the package's trained critic.
    critic = None

    def make_critic(*args, **kwargs):
        nonlocal critic
        critic = GenericMLPClassifier(*args, hidden_dim=128, **kwargs)
        return critic

    estimator = MINE(
        backbone_factory=make_critic,
        n_train_steps=10_000,
        train_batch_size=512,
        estimate_size=len(pool) - len(train),
        estimate_batch_size=5_000,
        device="cpu",
    )
    np.random.seed(seed)
    start = perf_counter()
    validation = estimator(scaled[:, :-1], scaled[:, -1:])
    fit_seconds = perf_counter() - start

    # One full batch pools ten copies before torchfd permutes the marginal inputs.
    start = perf_counter()
    test_tensor = torch.tensor(scaler.transform(test), dtype=torch.float32).repeat(
        10, 1
    )
    batches = [(test_tensor[:, :-1], test_tensor[:, -1:])]
    mine = critic.get_mutual_information(batches, DonskerVaradhanLoss(), device="cpu")
    test_seconds = perf_counter() - start
    return mine, validation, fit_seconds, test_seconds


def run_fit(benchmark, rho, seed):
    """Evaluate the three estimators on the same held-out pairs."""
    pool, train, test = samples(benchmark, rho, seed)
    fitted = fitted_mi(train, test)
    mine, validation, fit_seconds, test_seconds = fit_mine(pool, train, test, seed)

    u_test, y_test = test.T
    oracle = rho * u_test if benchmark == "Gaussian" else np.zeros_like(u_test)
    oracle_mi = -0.5 * np.log(np.mean((y_test - oracle) ** 2))
    return dict(
        benchmark=benchmark,
        rho=rho,
        seed=seed,
        mine=mine,
        oracle=oracle_mi,
        fitted=fitted,
        validation=validation,
        fit_seconds=fit_seconds,
        test_seconds=test_seconds,
    )


def run_missing(settings, directory, workers=24):
    """Append only missing benchmark, correlation and seed combinations."""
    path = directory / "runs.csv"
    done = set()
    if path.exists():
        with path.open() as file:
            done = {
                (r["benchmark"], float(r["rho"]), int(r["seed"]))
                for r in csv.DictReader(file)
            }
    pending = [key for key in settings if key not in done]
    if not pending:
        return 0

    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn")
    ) as pool:
        jobs = [pool.submit(run_fit, *key) for key in pending]
        with path.open("a", newline="") as file:
            writer = None
            for job in as_completed(jobs):
                row = job.result()
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=row.keys())
                    if file.tell() == 0:
                        writer.writeheader()
                writer.writerow(row)
                file.flush()
    return len(pending)
