# Course: AIE425 - Intelligent Recommender Systems (Fall 2026-2027)
# Assignment: Neighborhood-Based Collaborative Filtering and Clustering-Based CF
# Group: 8
# Group Members:
# 1. Mostafa Karam Yehia - 222101620
# 2. Mohamed Mahmoud Ghalwash - 222101431
# 3. Amr Wael Abdelrazek Abdelaal Mohamed - 222101121

"""
AIE425 - Intelligent Recommender Systems

Shared MovieLens 10M data loader.

Data protocol:
1. Load and clean ratings.
2. Create a fixed 20% test set.
3. Keep test users and items represented in training.
4. Split the remaining training data into subtrain and validation.
5. Use validation for parameter selection.
6. Refit on full training data before final test evaluation.

Missing ratings are structurally absent, never represented as zero.
"""

import json
import logging
import sys
import time

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from utils import config as C


# ---------------------------------------------------------
# Logging
# ---------------------------------------------------------

def get_logger(name="aie425"):
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)s | %(message)s",
                "%H:%M:%S",
            )
        )

        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False

    return logger


log = get_logger("data_loader")


# ---------------------------------------------------------
# Read MovieLens ratings
# ---------------------------------------------------------

def load_raw_ratings(path=None):
    """
    Read MovieLens 10M ratings.dat.

    Original format:
    user_id::item_id::rating::timestamp
    """

    path = Path(path) if path is not None else C.RATINGS_FILE

    if not path.exists():
        raise FileNotFoundError(
            f"Ratings file not found: {path}\n"
            "Expected location: dataset/ml-10M100K/ratings.dat"
        )

    start = time.perf_counter()

    # MovieLens uses :: as the field separator.
    df = pd.read_csv(
        path,
        sep=r"::",
        header=None,
        names=["user_id", "item_id", "rating", "timestamp"],
        engine="python",
    )

    for column in ["user_id", "item_id", "rating", "timestamp"]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    log.info(
        "Loaded %d raw ratings in %.2f seconds",
        len(df),
        time.perf_counter() - start,
    )

    return df

# ---------------------------------------------------------
# Clean ratings
# ---------------------------------------------------------

def clean_ratings(df):
    """
    Remove invalid records and resolve duplicate user-item pairs.

    Duplicate rule:
    Keep the record with the latest timestamp.
    If timestamps tie, keep the last row in file order.
    """

    df = df.copy()
    report = {"raw_rows": int(len(df))}

    df["_row_order"] = np.arange(len(df))

    # Missing identifiers or ratings
    missing = df[
        ["user_id", "item_id", "rating"]
    ].isna().any(axis=1)

    report["dropped_missing"] = int(missing.sum())
    df = df.loc[~missing].copy()

    # Invalid rating range
    valid_range = df["rating"].between(
        C.RATING_MIN,
        C.RATING_MAX,
    )

    report["dropped_out_of_range"] = int((~valid_range).sum())
    df = df.loc[valid_range].copy()

    # Rating must be on the 0.5-point MovieLens grid
    scaled = df["rating"].to_numpy() / C.RATING_STEP
    valid_grid = np.isclose(scaled, np.round(scaled))

    report["dropped_off_grid"] = int((~valid_grid).sum())
    df = df.loc[valid_grid].copy()

    # Convert identifiers to integer values
    df["user_id"] = df["user_id"].astype(np.int64)
    df["item_id"] = df["item_id"].astype(np.int64)

    # Missing timestamps are treated as the earliest timestamp.
    df["timestamp"] = df["timestamp"].fillna(0)

    duplicate_mask = df.duplicated(
        subset=["user_id", "item_id"],
        keep=False,
    )

    report["rows_in_duplicate_groups"] = int(
        duplicate_mask.sum()
    )

    if duplicate_mask.any():
        conflicts = (
            df.loc[duplicate_mask]
            .groupby(["user_id", "item_id"])["rating"]
            .nunique()
        )

        report["conflicting_duplicate_pairs"] = int(
            (conflicts > 1).sum()
        )
    else:
        report["conflicting_duplicate_pairs"] = 0

    # Stable sorting preserves original row order for timestamp ties.
    df = df.sort_values(
        ["timestamp", "_row_order"],
        kind="mergesort",
    )

    before = len(df)

    df = df.drop_duplicates(
        subset=["user_id", "item_id"],
        keep="last",
    )

    report["duplicates_removed"] = int(before - len(df))
    report["duplicate_rule"] = C.DUPLICATE_RULE

    df = df.sort_values(
        ["user_id", "item_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    df = df[
        ["user_id", "item_id", "rating", "timestamp"]
    ]

    report["clean_rows"] = int(len(df))
    report["n_users"] = int(df["user_id"].nunique())
    report["n_items"] = int(df["item_id"].nunique())

    log.info("Cleaning completed: %s", report)

    return df, report


# ---------------------------------------------------------
# Sparse matrix construction
# ---------------------------------------------------------

def build_csr(u, i, r, n_users, n_items):
    """
    Construct a sparse user-item matrix.

    Unobserved entries remain absent from the sparse matrix.
    """

    u = np.asarray(u, dtype=np.int64)
    i = np.asarray(i, dtype=np.int64)
    r = np.asarray(r, dtype=np.float64)

    matrix = sp.csr_matrix(
        (r, (u, i)),
        shape=(n_users, n_items),
    )

    if matrix.nnz != len(u):
        raise ValueError(
            "Duplicate user-item pairs found during matrix construction."
        )

    matrix.sort_indices()

    return matrix


# ---------------------------------------------------------
# User statistics
# ---------------------------------------------------------

def user_stats(R, ddof=None):
    """Calculate per-user statistics from observed ratings only."""

    R = sp.csr_matrix(R)

    if ddof is None:
        ddof = C.USER_STD_DDOF

    n_users = R.shape[0]

    counts = np.diff(R.indptr).astype(np.int64)

    row_indices = np.repeat(
        np.arange(n_users),
        counts,
    )

    sums = np.bincount(
        row_indices,
        weights=R.data,
        minlength=n_users,
    )

    means = np.full(n_users, np.nan)

    np.divide(
        sums,
        counts,
        out=means,
        where=counts > 0,
    )

    deviations = R.data - means[row_indices]

    squared_deviations = np.bincount(
        row_indices,
        weights=deviations ** 2,
        minlength=n_users,
    )

    denominator = counts - ddof

    variances = np.full(n_users, np.nan)

    np.divide(
        squared_deviations,
        denominator,
        out=variances,
        where=denominator > 0,
    )

    stds = np.sqrt(variances)

    return {
        "count": counts,
        "sum": sums,
        "mean": means,
        "std": stds,
    }


def item_stats(R):
    """Calculate per-item statistics from observed ratings."""

    R = sp.csr_matrix(R)

    n_items = R.shape[1]

    counts = np.bincount(
        R.indices,
        minlength=n_items,
    ).astype(np.int64)

    sums = np.bincount(
        R.indices,
        weights=R.data,
        minlength=n_items,
    )

    means = np.full(n_items, np.nan)

    np.divide(
        sums,
        counts,
        out=means,
        where=counts > 0,
    )

    return {
        "count": counts,
        "sum": sums,
        "mean": means,
    }


# ---------------------------------------------------------
# Split container
# ---------------------------------------------------------

@dataclass
class SplitData:

    n_users: int
    n_items: int

    u: np.ndarray
    i: np.ndarray
    r: np.ndarray

    idx: dict

    user_ids: np.ndarray
    item_ids: np.ndarray

    report: dict = field(default_factory=dict)

    _cache: dict = field(
        default_factory=dict,
        repr=False,
    )

    def pairs(self, partition):
        """Return user, item and rating arrays for a partition."""

        indices = self.idx[partition]

        return (
            self.u[indices],
            self.i[indices],
            self.r[indices],
        )

    def matrix(self, partition):
        """Return a cached sparse matrix for a partition."""

        if partition not in self._cache:

            u, i, r = self.pairs(partition)

            self._cache[partition] = build_csr(
                u,
                i,
                r,
                self.n_users,
                self.n_items,
            )

        return self._cache[partition]


# ---------------------------------------------------------
# Coverage enforcement
# ---------------------------------------------------------

def _enforce_coverage(
    u,
    i,
    held_out_indices,
    base_indices,
    n_users,
    n_items,
):
    """
    Ensure every held-out user and item exists in the base partition.

    Pairs that violate this condition are returned to the base partition.
    """

    users_present = np.zeros(n_users, dtype=bool)
    items_present = np.zeros(n_items, dtype=bool)

    users_present[u[base_indices]] = True
    items_present[i[base_indices]] = True

    valid = (
        users_present[u[held_out_indices]]
        & items_present[i[held_out_indices]]
    )

    kept = held_out_indices[valid]
    moved = held_out_indices[~valid]

    new_base = np.concatenate(
        [base_indices, moved]
    )

    return kept, moved, new_base


# ---------------------------------------------------------
# Build fixed train / validation / test partitions
# ---------------------------------------------------------

def build_split(df, report=None):

    user_ids, u = np.unique(
        df["user_id"].to_numpy(),
        return_inverse=True,
    )

    item_ids, i = np.unique(
        df["item_id"].to_numpy(),
        return_inverse=True,
    )

    r = df["rating"].to_numpy(dtype=np.float64)

    n_ratings = len(r)
    n_users = len(user_ids)
    n_items = len(item_ids)

    rng = np.random.default_rng(C.SEED)

    # First split: test candidates and training candidates.
    permutation = rng.permutation(n_ratings)

    n_test = int(round(C.TEST_FRACTION * n_ratings))

    test_candidates = permutation[:n_test]
    train_indices = permutation[n_test:]

    test_indices, moved_test, train_indices = _enforce_coverage(
        u,
        i,
        test_candidates,
        train_indices,
        n_users,
        n_items,
    )

    # Second split: validation and subtrain.
    permutation_2 = rng.permutation(len(train_indices))

    n_validation = int(
        round(C.VALIDATION_FRACTION * len(train_indices))
    )

    validation_candidates = train_indices[
        permutation_2[:n_validation]
    ]

    subtrain_indices = train_indices[
        permutation_2[n_validation:]
    ]

    validation_indices, moved_validation, subtrain_indices = (
        _enforce_coverage(
            u,
            i,
            validation_candidates,
            subtrain_indices,
            n_users,
            n_items,
        )
    )

    # Sort indices to make the partitions deterministic in storage.
    train_indices = np.sort(train_indices)
    test_indices = np.sort(test_indices)
    subtrain_indices = np.sort(subtrain_indices)
    validation_indices = np.sort(validation_indices)

    split_report = dict(report or {})

    split_report.update({
        "seed": C.SEED,
        "n_ratings": n_ratings,
        "n_users": n_users,
        "n_items": n_items,
        "n_train": len(train_indices),
        "n_test": len(test_indices),
        "n_subtrain": len(subtrain_indices),
        "n_validation": len(validation_indices),
        "test_pairs_moved_back_to_train": len(moved_test),
        "validation_pairs_moved_back_to_subtrain": len(moved_validation),
    })

    split = SplitData(
        n_users=n_users,
        n_items=n_items,
        u=u.astype(np.int64),
        i=i.astype(np.int64),
        r=r,
        idx={
            "train": train_indices,
            "test": test_indices,
            "subtrain": subtrain_indices,
            "val": validation_indices,
        },
        user_ids=user_ids,
        item_ids=item_ids,
        report=split_report,
    )

    _check_split(split)

    return split


# ---------------------------------------------------------
# Split validation
# ---------------------------------------------------------

def _check_split(split):

    train = split.idx["train"]
    test = split.idx["test"]

    subtrain = split.idx["subtrain"]
    validation = split.idx["val"]

    assert len(np.intersect1d(train, test)) == 0
    assert len(np.intersect1d(subtrain, validation)) == 0

    assert len(
        np.union1d(subtrain, validation)
    ) == len(train)

    train_users = np.unique(split.u[train])
    train_items = np.unique(split.i[train])

    assert np.isin(split.u[test], train_users).all()
    assert np.isin(split.i[test], train_items).all()

    subtrain_users = np.unique(split.u[subtrain])
    subtrain_items = np.unique(split.i[subtrain])

    assert np.isin(split.u[validation], subtrain_users).all()
    assert np.isin(split.i[validation], subtrain_items).all()

    assert split.r.min() >= C.RATING_MIN
    assert split.r.max() <= C.RATING_MAX


# ---------------------------------------------------------
# Cached split entry point
# ---------------------------------------------------------

def get_split(force=False):
    """
    Load the existing fixed split or create it if no valid cache exists.

    force=True rebuilds the split.
    """

    C.ensure_dirs()

    metadata = np.array(
        [
            C.SEED,
            C.TEST_FRACTION,
            C.VALIDATION_FRACTION,
        ],
        dtype=np.float64,
    )

    if (
        C.SPLIT_CACHE.exists()
        and C.CLEANING_REPORT.exists()
        and not force
    ):

        cached = np.load(C.SPLIT_CACHE)

        if np.array_equal(cached["meta"], metadata):

            with open(
                C.CLEANING_REPORT,
                "r",
                encoding="utf-8",
            ) as file:
                report = json.load(file)

            split = SplitData(
                n_users=len(cached["user_ids"]),
                n_items=len(cached["item_ids"]),
                u=cached["u"],
                i=cached["i"],
                r=cached["r"],
                idx={
                    "train": cached["idx_train"],
                    "test": cached["idx_test"],
                    "subtrain": cached["idx_subtrain"],
                    "val": cached["idx_val"],
                },
                user_ids=cached["user_ids"],
                item_ids=cached["item_ids"],
                report=report,
            )

            _check_split(split)

            log.info("Loaded existing fixed split.")

            return split

    # Build a new split.
    raw = load_raw_ratings()

    cleaned, cleaning_report = clean_ratings(raw)

    split = build_split(
        cleaned,
        cleaning_report,
    )

    np.savez_compressed(
        C.SPLIT_CACHE,
        u=split.u,
        i=split.i,
        r=split.r,
        user_ids=split.user_ids,
        item_ids=split.item_ids,
        idx_train=split.idx["train"],
        idx_test=split.idx["test"],
        idx_subtrain=split.idx["subtrain"],
        idx_val=split.idx["val"],
        meta=metadata,
    )

    with open(
        C.CLEANING_REPORT,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(split.report, file, indent=4)

    log.info("Created and saved fixed data partitions.")

    return split


# ---------------------------------------------------------
# Dataset profile
# ---------------------------------------------------------

def dataset_profile(split):

    total_ratings = len(split.r)

    possible_ratings = (
        split.n_users * split.n_items
    )

    density = (
        total_ratings / possible_ratings
    )

    return {
        "users": split.n_users,
        "items": split.n_items,
        "ratings": total_ratings,
        "density_pct": density * 100,
        "sparsity_pct": (1 - density) * 100,
        "train": len(split.idx["train"]),
        "test": len(split.idx["test"]),
        "subtrain": len(split.idx["subtrain"]),
        "validation": len(split.idx["val"]),
    }


# ---------------------------------------------------------
# Run this file directly to test the loader
# ---------------------------------------------------------

if __name__ == "__main__":

    split = get_split()

    print("\nDATASET PROFILE")

    for key, value in dataset_profile(split).items():
        print(f"{key:20}: {value}")

    print("\nCLEANING REPORT")

    print(
        json.dumps(
            split.report,
            indent=4,
        )
    )