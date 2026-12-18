# Course: AIE425 - Intelligent Recommender Systems (Fall 2026-2027)
# Assignment: Neighborhood-Based Collaborative Filtering and Clustering-Based CF
# Group: 8
# Group Members:
# 1. Mostafa Karam Yehia - 222101620
# 2. Mohamed Mahmoud Ghalwash - 222101431
# 3. Amr Wael Abdelrazek Abdelaal Mohamed - 222101121


"""
AIE425 Intelligent Recommender Systems
Fall 2026–2027

File: utils/prediction.py

Responsibility:
Section 2 Part 1 and Section 3 Part 1.

Neighborhood-based rating prediction.

Mathematical definition
-----------------------

r_hat(u,i) = mean(u) +
    sum[v in N_k(u), i in I_v] s(u,v) * (r(v,i) - mean(v))
    ----------------------------------------------------------------
    sum[v in N_k(u), i in I_v] |s(u,v)|

Where:
- N_k(u): top-k positive-similarity neighbors of user u.
- s(u,v): similarity between users u and v.
- r(v,i): rating given by neighbor v to item i.
- mean(u): mean training rating of target user u.
- mean(v): mean training rating of neighbor v.

Only neighbors who rated item i contribute to the prediction.

If a prediction cannot be calculated, it remains NaN and receives
an explicit status. Missing predictions are never replaced by zero.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp

from utils import config as C


STATUS_OK = "ok"
STATUS_EMPTY = "empty_neighborhood"
STATUS_NO_RATER = "no_neighbor_rated_item"

DEN_TOL = 1e-12


def get_user_means(R):
    """
    Calculate each user's mean rating from the supplied training matrix.

    Users without training ratings receive NaN.
    """
    R = sp.csr_matrix(R, dtype=np.float64)

    sums = np.asarray(R.sum(axis=1)).ravel()
    counts = np.diff(R.indptr)

    means = np.full(R.shape[0], np.nan, dtype=float)

    valid = counts > 0
    means[valid] = sums[valid] / counts[valid]

    return means


def predict_pairs(
    R,
    means,
    test_u,
    test_i,
    test_r,
    neighborhoods,
    clip=False
):
    """
    Predict requested user-item pairs using mean-centered neighborhood CF.

    Parameters
    ----------
    R : scipy sparse matrix
        Training user-item rating matrix.

    means : numpy array
        User means calculated from R.

    test_u : array
        Target user indices.

    test_i : array
        Requested item indices.

    test_r : array
        Actual ratings, retained for evaluation.

    neighborhoods : dict
        Mapping:
            target_user_index -> Neighborhood object

        Each Neighborhood must contain:
            ids  : neighbor user indices
            sims : corresponding similarity values

    clip : bool
        If True, clip predictions to the rating scale.

    Returns
    -------
    pandas DataFrame
        user, item, actual, pred, status, n_list, n_used, den
    """

    R = sp.csr_matrix(R, dtype=np.float64)
    means = np.asarray(means, dtype=float)

    test_u = np.asarray(test_u, dtype=np.int64)
    test_i = np.asarray(test_i, dtype=np.int64)
    test_r = np.asarray(test_r, dtype=float)

    n = len(test_u)

    if not (len(test_i) == len(test_r) == n):
        raise ValueError(
            "test_u, test_i, and test_r must have equal lengths."
        )

    if len(means) != R.shape[0]:
        raise ValueError(
            "The means array must have one value per user."
        )

    if n > 0:
        if (
            np.any(test_u < 0)
            or np.any(test_u >= R.shape[0])
            or np.any(test_i < 0)
            or np.any(test_i >= R.shape[1])
        ):
            raise ValueError(
                "A user or item index is outside matrix bounds."
            )

    # Missing predictions remain NaN.
    pred = np.full(n, np.nan, dtype=float)

    n_list = np.zeros(n, dtype=np.int32)
    n_used = np.zeros(n, dtype=np.int32)
    den_out = np.zeros(n, dtype=float)

    status = np.full(
        n,
        STATUS_EMPTY,
        dtype=object
    )

    # Group requested pairs by target user.
    groups = pd.Series(
        np.arange(n)
    ).groupby(test_u, sort=False).indices

    for user_id, positions in groups.items():

        user_id = int(user_id)

        neighborhood = neighborhoods.get(user_id)

        # No available neighbors.
        if (
            neighborhood is None
            or len(neighborhood.ids) == 0
        ):
            continue

        if not np.isfinite(means[user_id]):
            raise ValueError(
                f"Target user {user_id} has an undefined training mean."
            )

        neighbor_ids = np.asarray(
            neighborhood.ids,
            dtype=np.int64
        )

        similarities = np.asarray(
            neighborhood.sims,
            dtype=float
        )

        if len(neighbor_ids) != len(similarities):
            raise ValueError(
                f"Neighbor IDs and similarities mismatch for user {user_id}."
            )

        if (
            np.any(neighbor_ids < 0)
            or np.any(neighbor_ids >= R.shape[0])
        ):
            raise ValueError(
                f"Invalid neighbor index for user {user_id}."
            )

        if not np.all(np.isfinite(similarities)):
            raise ValueError(
                f"Non-finite similarity found for user {user_id}."
            )

        # Neighborhoods must contain positive similarities only.
        if np.any(similarities <= 0):
            raise ValueError(
                "Neighborhoods must contain positive similarities only."
            )

        # Retrieve only the selected neighbors' ratings.
        # We do not densify the complete user-item matrix.
        block = R[neighbor_ids].toarray()

        # MovieLens ratings are always positive when observed.
        rated_mask = block > 0

        neighbor_means = means[neighbor_ids]

        if not np.all(np.isfinite(neighbor_means)):
            raise ValueError(
                "A selected neighbor has an undefined training mean."
            )

        # Center neighbor ratings using their full training means.
        centered_values = np.where(
            rated_mask,
            block - neighbor_means[:, None],
            0.0
        )

        # Calculate the numerator and denominator for every item.
        numerator_all = similarities @ centered_values

        denominator_all = (
            np.abs(similarities) @ rated_mask.astype(float)
        )

        # Number of selected neighbors who rated each item.
        used_all = rated_mask.sum(axis=0)

        # Retrieve only the requested items for this target user.
        requested_items = test_i[positions]

        numerator = numerator_all[requested_items]
        denominator = denominator_all[requested_items]

        has_prediction = denominator > DEN_TOL

        predictions = np.full(
            len(positions),
            np.nan,
            dtype=float
        )

        predictions[has_prediction] = (
            means[user_id]
            + numerator[has_prediction]
            / denominator[has_prediction]
        )

        if clip:
            predictions[has_prediction] = np.clip(
                predictions[has_prediction],
                C.RATING_MIN,
                C.RATING_MAX
            )

        pred[positions] = predictions

        n_list[positions] = len(neighbor_ids)

        n_used[positions] = used_all[requested_items]

        den_out[positions] = denominator

        status[positions] = np.where(
            has_prediction,
            STATUS_OK,
            STATUS_NO_RATER
        )

    result = pd.DataFrame({
        "user": test_u,
        "item": test_i,
        "actual": test_r,
        "pred": pred,
        "status": status,
        "n_list": n_list,
        "n_used": n_used,
        "den": den_out
    })

    return result


def _selftest():
    """Verify prediction calculations and missing-prediction handling."""

    dense = np.array([
        [3.0, 4.0, 0.0],
        [4.0, 0.0, 5.0],
        [2.0, 0.0, 1.0],
        [0.0, 0.0, 0.0]
    ])

    R = sp.csr_matrix(dense)

    means = np.array([
        3.5,
        4.5,
        1.5,
        np.nan
    ])

    from utils.similarity import Neighborhood

    neighborhood = Neighborhood(
        ids=np.array([1, 2]),
        sims=np.array([0.5, 0.25]),
        orig_sims=np.array([0.5, 0.25]),
        n_common=np.array([1, 1])
    )

    result = predict_pairs(
        R=R,
        means=means,
        test_u=[0, 0],
        test_i=[2, 1],
        test_r=[4.0, 4.0],
        neighborhoods={0: neighborhood}
    )

    expected = (
        3.5
        + (
            0.5 * (5.0 - 4.5)
            + 0.25 * (1.0 - 1.5)
        ) / 0.75
    )

    assert np.isclose(
        result.loc[0, "pred"],
        expected
    )

    assert result.loc[0, "status"] == STATUS_OK

    # Neither neighbor rated item 1.
    assert np.isnan(result.loc[1, "pred"])

    assert (
        result.loc[1, "status"]
        == STATUS_NO_RATER
    )

    # Test an empty neighborhood.
    empty_neighborhood = Neighborhood(
        ids=np.array([], dtype=int),
        sims=np.array([], dtype=float),
        orig_sims=np.array([], dtype=float),
        n_common=np.array([], dtype=int)
    )

    result_empty = predict_pairs(
        R=R,
        means=means,
        test_u=[0],
        test_i=[2],
        test_r=[4.0],
        neighborhoods={0: empty_neighborhood}
    )

    assert np.isnan(result_empty.loc[0, "pred"])

    assert (
        result_empty.loc[0, "status"]
        == STATUS_EMPTY
    )

    print("Prediction self-test PASSED.")
    print(f"Expected prediction: {expected:.6f}")
    print("Missing prediction handling: PASSED")


if __name__ == "__main__":
    _selftest()
