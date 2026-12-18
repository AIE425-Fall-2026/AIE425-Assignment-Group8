# Course: AIE425 - Intelligent Recommender Systems (Fall 2026-2027)
# Assignment: Neighborhood-Based Collaborative Filtering and Clustering-Based CF
# Group: 8
# Group Members:
# 1. Mostafa Karam Yehia - 222101620
# 2. Mohamed Mahmoud Ghalwash - 222101431
# 3. Amr Wael Abdelrazek Abdelaal Mohamed - 222101121

"""Reproducible selection of the assignment's 30 target users."""

import numpy as np
import pandas as pd

from utils import config as C
from utils.data_loader import SplitData


def select_target_users(split, force=False):
    C.ensure_dirs()

    if C.TARGET_USERS_CSV.exists() and not force:
        saved = pd.read_csv(C.TARGET_USERS_CSV)

        if len(saved) == C.N_TARGET_USERS:
            return saved

    n_train = np.bincount(
        split.u[split.idx["train"]],
        minlength=split.n_users,
    )

    n_test = np.bincount(
        split.u[split.idx["test"]],
        minlength=split.n_users,
    )

    n_subtrain = np.bincount(
        split.u[split.idx["subtrain"]],
        minlength=split.n_users,
    )

    n_validation = np.bincount(
        split.u[split.idx["val"]],
        minlength=split.n_users,
    )

    eligible = np.flatnonzero(
        (n_train >= C.MIN_TRAIN_RATINGS_TARGET)
        & (n_test >= C.MIN_TEST_RATINGS_TARGET)
    )

    if len(eligible) < C.N_TARGET_USERS:
        raise ValueError(
            f"Only {len(eligible)} eligible users found. "
            f"The assignment requires {C.N_TARGET_USERS}."
        )

    # Sort by training activity, then divide into three groups.
    ordered = eligible[
        np.lexsort((eligible, n_train[eligible]))
    ]

    groups = np.array_split(ordered, 3)

    rng = np.random.default_rng(C.SEED)

    train_sums = np.bincount(
        split.u[split.idx["train"]],
        weights=split.r[split.idx["train"]],
        minlength=split.n_users,
    )

    rows = []

    for group_name, group_users in zip(
        C.ACTIVITY_GROUPS,
        groups,
    ):

        if len(group_users) < C.N_TARGET_PER_GROUP:
            raise ValueError(
                f"Not enough eligible users in {group_name} group."
            )

        selected = rng.choice(
            group_users,
            size=C.N_TARGET_PER_GROUP,
            replace=False,
        )

        for user in np.sort(selected):

            rows.append({
                "user_idx": int(user),
                "user_id": int(split.user_ids[user]),
                "group": group_name,
                "n_train": int(n_train[user]),
                "n_subtrain": int(n_subtrain[user]),
                "n_val": int(n_validation[user]),
                "n_test": int(n_test[user]),
                "train_mean": float(
                    train_sums[user] / n_train[user]
                ),
            })

    result = pd.DataFrame(rows)

    if len(result) != C.N_TARGET_USERS:
        raise RuntimeError("Target-user selection did not produce 30 users.")

    if not result["user_idx"].is_unique:
        raise RuntimeError("Duplicate target users selected.")

    result.to_csv(C.TARGET_USERS_CSV, index=False)

    return result


def target_pairs(split, partition, target_users):
    """Return partition pairs belonging only to selected target users."""

    users, items, ratings = split.pairs(partition)

    mask = np.isin(
        users,
        np.asarray(target_users),
    )

    return users[mask], items[mask], ratings[mask]


if __name__ == "__main__":

    from utils.data_loader import get_split

    split = get_split()

    targets = select_target_users(
        split,
        force=True,
    )

    print(targets.to_string(index=False))

    print("\nGroup counts:")
    print(targets.groupby("group").size())