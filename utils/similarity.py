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

Shared utility: User-user similarity calculations.

Supports:
- Raw cosine similarity
- Mean-centered cosine similarity
- Pearson correlation
- Significance weighting
- Top-k positive-neighbor selection

"""

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from utils import config as C
from utils.data_loader import user_stats, get_logger

log = get_logger("similarity")

VAR_TOL = 1e-12

# Reason codes for undefined or excluded comparisons.
CODE_OK = 0
CODE_NO_OVERLAP = 1
CODE_TOO_FEW = 2
CODE_ZERO_NORM = 3
CODE_ZERO_VAR = 4
CODE_SELF = 5

REASON_LABELS = {
    CODE_OK: "ok",
    CODE_NO_OVERLAP: "no_overlap",
    CODE_TOO_FEW: "too_few_common_items",
    CODE_ZERO_NORM: "zero_norm",
    CODE_ZERO_VAR: "zero_variance",
    CODE_SELF: "self_comparison",
}


@dataclass
class SimResult:
    """Similarity results for target users against candidate users."""

    method: str
    target_ids: np.ndarray
    cand_ids: np.ndarray
    sim: np.ndarray
    n_common: np.ndarray
    reason: np.ndarray
    n_pairs_attempted: int
    n_pairs_with_overlap: int

    def reason_counts(self):
        """Count comparison outcomes by reason."""
        return {
            label: int(np.sum(self.reason == code))
            for code, label in REASON_LABELS.items()
        }


@dataclass
class Neighborhood:
    """Ordered neighbor list for one target user."""

    ids: np.ndarray
    sims: np.ndarray
    orig_sims: np.ndarray
    n_common: np.ndarray


class UserSimilarityEngine:
    """
    Calculate similarities between selected target users and candidate users.

    R must be the sparse user-item matrix used for model fitting.
    R_targets must contain the corresponding target-user rows from R.

    Only the target-user x candidate-user similarity matrices are dense.
    The complete user-item matrix remains sparse.
    """

    def __init__(self, R, user_ids=None):
        start = time.perf_counter()

        R = sp.csr_matrix(R, dtype=np.float64)
        R.sum_duplicates()
        R.sort_indices()

        self.n_users, self.n_items = R.shape

        self.user_ids = (
            np.arange(self.n_users)
            if user_ids is None
            else np.asarray(user_ids)
        )

        if len(self.user_ids) != self.n_users:
            raise ValueError(
                "user_ids length must equal the number of users in R."
            )

        stats = user_stats(R)

        # Full training means; empty users cannot have co-rated items.
        means = np.where(
            stats["count"] > 0,
            stats["mean"],
            0.0
        )

        RT = R.T.tocsr()
        RT.sort_indices()

        def make_transposed_matrix(data):
            return sp.csr_matrix(
                (data, RT.indices, RT.indptr),
                shape=RT.shape,
                copy=False
            )

        centered = RT.data - means[RT.indices]

        self.RT = RT
        self.BT = make_transposed_matrix(
            np.ones_like(RT.data)
        )
        self.R2T = make_transposed_matrix(
            RT.data ** 2
        )
        self.CT = make_transposed_matrix(centered)
        self.C2T = make_transposed_matrix(centered ** 2)

        self.build_seconds = time.perf_counter() - start

        log.info(
            "Similarity engine initialized: %d users, %d items, %.2fs",
            self.n_users,
            self.n_items,
            self.build_seconds
        )

    def compute(
        self,
        R_targets,
        target_ids,
        methods=None,
        chunk=10
    ):
        """
        Compute similarities for selected target users.

        Parameters
        ----------
        R_targets : sparse matrix
            Target-user rows from the same training matrix R.
        target_ids : array
            Global user indices corresponding to R_targets.
        methods : list
            Similarity methods to calculate.
        chunk : int
            Number of target users processed per chunk.

        Returns
        -------
        dict:
            Similarity method -> SimResult
        """

        if methods is None:
            methods = C.SIMILARITY_METHODS

        start = time.perf_counter()

        A_all = sp.csr_matrix(
            R_targets,
            dtype=np.float64
        )

        target_ids = np.asarray(target_ids)

        T = A_all.shape[0]
        M = self.n_users

        if A_all.shape[1] != self.n_items:
            raise ValueError("R_targets has an incorrect item dimension.")

        if len(target_ids) != T:
            raise ValueError("target_ids length does not match R_targets.")

        if chunk < 1:
            raise ValueError("chunk must be at least 1.")

        unknown = set(methods) - set(C.SIMILARITY_METHODS)
        if unknown:
            raise ValueError(f"Unknown similarity methods: {unknown}")

        n_common = np.zeros(
            (T, M),
            dtype=np.int32
        )

        similarities = {
            method: np.full((T, M), np.nan)
            for method in methods
        }

        reasons = {
            method: np.zeros((T, M), dtype=np.int8)
            for method in methods
        }

        self_mask_all = np.zeros(
            (T, M),
            dtype=bool
        )

        for start_row in range(0, T, chunk):

            end_row = min(start_row + chunk, T)
            A = A_all[start_row:end_row]

            stats = user_stats(A)

            row_indices = np.repeat(
                np.arange(A.shape[0]),
                np.diff(A.indptr)
            )

            # Binary observation matrix.
            B = A.copy()
            B.data = np.ones_like(A.data)

            # Squared raw ratings.
            A2 = A.copy()
            A2.data = A.data ** 2

            # Target-centered ratings using full training means.
            target_means = np.where(
                stats["count"] > 0,
                stats["mean"],
                0.0
            )

            Ac = A.copy()
            Ac.data = A.data - target_means[row_indices]

            Ac2 = Ac.copy()
            Ac2.data = Ac.data ** 2

            # Number of co-rated items.
            n = (B @ self.BT).toarray()

            # Raw cosine numerator.
            dot = (A @ self.RT).toarray()

            # Raw cosine squared norms on co-rated items.
            su2 = (A2 @ self.BT).toarray()
            sv2 = (B @ self.R2T).toarray()

            # Co-rated raw sums for Pearson.
            su = (A @ self.BT).toarray()
            sv = (B @ self.RT).toarray()

            # Mean-centered cosine numerator and squared norms.
            dot_centered = (Ac @ self.CT).toarray()
            cu2 = (Ac2 @ self.BT).toarray()
            cv2 = (B @ self.C2T).toarray()

            # Exclude each target user from its own candidate list.
            is_self = (
                target_ids[start_row:end_row, None]
                == self.user_ids[None, :]
            )

            n_common[start_row:end_row] = n.astype(np.int32)
            self_mask_all[start_row:end_row] = is_self

            safe_n = np.maximum(n, 1.0)

            for method in methods:

                if method == C.SIM_RAW_COSINE:

                    numerator = dot
                    norm_a = su2
                    norm_b = sv2

                    undefined = (
                        (norm_a <= VAR_TOL)
                        | (norm_b <= VAR_TOL)
                    )

                    undefined_code = CODE_ZERO_NORM

                elif method == C.SIM_MC_COSINE:

                    numerator = dot_centered
                    norm_a = cu2
                    norm_b = cv2

                    undefined = (
                        (norm_a <= VAR_TOL)
                        | (norm_b <= VAR_TOL)
                    )

                    undefined_code = CODE_ZERO_NORM

                elif method == C.SIM_PEARSON:

                    # Pearson centers only the co-rated observations.
                    norm_a = su2 - (su ** 2 / safe_n)
                    norm_b = sv2 - (sv ** 2 / safe_n)

                    numerator = dot - (su * sv / safe_n)

                    undefined = (
                        (norm_a <= VAR_TOL)
                        | (norm_b <= VAR_TOL)
                    )

                    undefined_code = CODE_ZERO_VAR

                else:
                    raise ValueError(
                        f"Unsupported similarity method: {method}"
                    )

                reason = np.full(
                    n.shape,
                    CODE_OK,
                    dtype=np.int8
                )

                reason[undefined] = undefined_code

                min_common = C.MIN_COMMON[method]

                reason[n < min_common] = CODE_TOO_FEW
                reason[n == 0] = CODE_NO_OVERLAP
                reason[is_self] = CODE_SELF

                valid = reason == CODE_OK

                output = np.full(
                    n.shape,
                    np.nan,
                    dtype=np.float64
                )

                denominator = np.sqrt(
                    norm_a[valid] * norm_b[valid]
                )

                output[valid] = (
                    numerator[valid] / denominator
                )

                # Protect against tiny floating-point excursions.
                np.clip(
                    output,
                    -1.0,
                    1.0,
                    out=output
                )

                similarities[method][start_row:end_row] = output
                reasons[method][start_row:end_row] = reason

        attempted = int(
            T * M - self_mask_all.sum()
        )

        with_overlap = int(
            ((n_common > 0) & ~self_mask_all).sum()
        )

        log.info(
            "Computed %d target users against %d candidates "
            "(%d comparisons; %d with overlap) in %.2fs",
            T,
            M,
            attempted,
            with_overlap,
            time.perf_counter() - start
        )

        return {
            method: SimResult(
                method=method,
                target_ids=target_ids,
                cand_ids=self.user_ids,
                sim=similarities[method],
                n_common=n_common,
                reason=reasons[method],
                n_pairs_attempted=attempted,
                n_pairs_with_overlap=with_overlap
            )
            for method in methods
        }


def apply_discount(sim, n_common, beta):
    """
    Significance weighting:

        discounted_similarity =
            similarity * min(1, n_common / beta)

    Undefined similarities remain NaN.
    """

    if beta is None or beta <= 0:
        raise ValueError("beta must be greater than zero.")

    sim = np.asarray(sim, dtype=float)
    n_common = np.asarray(n_common, dtype=float)

    if sim.shape != n_common.shape:
        raise ValueError("sim and n_common must have the same shape.")

    return sim * np.minimum(
        1.0,
        n_common / float(beta)
    )


def rank_positions(sim_row, cand_ids, k):
    """
    Return positions of the top-k strictly positive similarities.

    Ties are resolved by smaller candidate user index.
    Undefined and negative similarities are excluded.
    """

    if k < 1:
        raise ValueError("k must be at least 1.")

    sim_row = np.asarray(sim_row, dtype=float)
    cand_ids = np.asarray(cand_ids)

    if len(sim_row) != len(cand_ids):
        raise ValueError("Similarity row and candidate IDs mismatch.")

    valid = (
        np.isfinite(sim_row)
        & (sim_row > 0)
    )

    positions = np.flatnonzero(valid)

    order = np.lexsort(
        (
            cand_ids[positions],
            -sim_row[positions]
        )
    )

    return positions[order][:k]


def build_neighborhoods(res, k, beta=None):
    """
    Build top-k positive neighborhoods for every target user.

    If beta is provided, discounted similarities determine ranking
    and are stored as the prediction weights.
    """

    neighborhoods = {}

    for row, user_id in enumerate(res.target_ids):

        original = res.sim[row]

        if beta is None:
            ranked_similarity = original
        else:
            ranked_similarity = apply_discount(
                original,
                res.n_common[row],
                beta
            )

        positions = rank_positions(
            ranked_similarity,
            res.cand_ids,
            k
        )

        neighborhoods[int(user_id)] = Neighborhood(
            ids=res.cand_ids[positions],
            sims=ranked_similarity[positions],
            orig_sims=original[positions],
            n_common=res.n_common[row, positions]
        )

    return neighborhoods


def neighbor_replacement_pct(before, after):
    """
    Calculate percentage of original neighbors replaced.

    Replacement percentage =
        100 * (1 - intersection / original_neighbor_count)

    Returns:
        per_user: dictionary of percentages
        average: mean over users with defined percentages
    """

    per_user = {}

    for user_id, old_nb in before.items():

        old_set = set(old_nb.ids.tolist())
        new_set = set(after[user_id].ids.tolist())

        if not old_set:
            per_user[user_id] = np.nan
        else:
            overlap = len(old_set & new_set)

            per_user[user_id] = (
                100.0 * (1.0 - overlap / len(old_set))
            )

    values = np.array(
        [
            value
            for value in per_user.values()
            if np.isfinite(value)
        ]
    )

    average = (
        float(values.mean())
        if len(values)
        else np.nan
    )

    return per_user, average


def save_similarities(results, path):
    """Save similarity arrays at full numerical precision."""

    if not results:
        raise ValueError("No similarity results to save.")

    first = next(iter(results.values()))

    payload = {
        "target_ids": first.target_ids,
        "cand_ids": first.cand_ids,
        "n_common": first.n_common,
        "attempted": np.array([
            first.n_pairs_attempted,
            first.n_pairs_with_overlap
        ])
    }

    for method, result in results.items():
        payload[f"sim_{method}"] = result.sim
        payload[f"reason_{method}"] = result.reason

    np.savez_compressed(path, **payload)


def load_similarities(path):
    """Load saved similarity results."""

    results = {}

    with np.load(path) as data:

        for key in data.files:

            if not key.startswith("sim_"):
                continue

            method = key[4:]

            results[method] = SimResult(
                method=method,
                target_ids=data["target_ids"],
                cand_ids=data["cand_ids"],
                sim=data[key],
                n_common=data["n_common"],
                reason=data[f"reason_{method}"],
                n_pairs_attempted=int(data["attempted"][0]),
                n_pairs_with_overlap=int(data["attempted"][1])
            )

    return results


def _naive_similarity(R, means, user_a, user_b, method):
    """Reference implementation used only by the synthetic self-test."""

    a = R[user_a]
    b = R[user_b]

    common = np.flatnonzero(
        (a > 0) & (b > 0)
    )

    n = len(common)

    if n < C.MIN_COMMON[method]:
        return np.nan, n

    x = a[common].astype(float)
    y = b[common].astype(float)

    if method == C.SIM_MC_COSINE:
        x = x - means[user_a]
        y = y - means[user_b]

    elif method == C.SIM_PEARSON:
        x = x - x.mean()
        y = y - y.mean()

    denominator = np.sqrt(
        np.sum(x ** 2) * np.sum(y ** 2)
    )

    if denominator <= VAR_TOL:
        return np.nan, n

    return float(np.sum(x * y) / denominator), n


def _selftest():
    """Compare sparse calculations against brute-force calculations."""

    rng = np.random.default_rng(C.SEED)

    dense = (
        np.round(
            rng.integers(1, 11, size=(25, 14)) / 2.0,
            1
        )
        * (rng.random((25, 14)) < 0.45)
    )

    # Synthetic constant-rating users for undefined-value checks.
    dense[3, :] = 0
    dense[3, [1, 2, 5]] = 3.0

    dense[4, :] = 0
    dense[4, [1, 2, 5]] = [1.0, 3.0, 5.0]

    R = sp.csr_matrix(dense)

    stats = user_stats(R)

    means = np.where(
        stats["count"] > 0,
        stats["mean"],
        0.0
    )

    engine = UserSimilarityEngine(R)

    target_ids = np.arange(0, 25, 2)

    results = engine.compute(
        R[target_ids],
        target_ids,
        chunk=4
    )

    mismatches = 0

    for method in C.SIMILARITY_METHODS:

        result = results[method]

        for row, user_a in enumerate(target_ids):

            for user_b in range(25):

                if user_a == user_b:
                    continue

                expected, common_count = _naive_similarity(
                    dense,
                    means,
                    user_a,
                    user_b,
                    method
                )

                actual = result.sim[row, user_b]

                assert (
                    result.n_common[row, user_b]
                    == common_count
                )

                both_nan = (
                    np.isnan(expected)
                    and np.isnan(actual)
                )

                if not both_nan and not np.isclose(
                    expected,
                    actual,
                    atol=1e-9
                ):
                    mismatches += 1
                    print(
                        "Mismatch:",
                        method,
                        user_a,
                        user_b,
                        expected,
                        actual
                    )

    assert mismatches == 0, (
        f"{mismatches} similarity calculations did not match."
    )

    discounted = apply_discount(
        np.array([0.8, -0.8, np.nan]),
        np.array([2, 2, 2]),
        5
    )

    assert np.isclose(discounted[0], 0.32)
    assert np.isclose(discounted[1], -0.32)
    assert np.isnan(discounted[2])

    print("Similarity self-test PASSED.")
    print("Sparse results match brute-force calculations.")
    print(
        "Pearson reason counts:",
        results[C.SIM_PEARSON].reason_counts()
    )


if __name__ == "__main__":
    _selftest()
