# Course: AIE425 - Intelligent Recommender Systems (Fall 2026-2027)
# Assignment: Neighborhood-Based Collaborative Filtering and Clustering-Based CF
# Group: 8
# Group Members:
# 1. Mostafa Karam Yehia - 222101620
# 2. Mohamed Mahmoud Ghalwash - 222101431
# 3. Amr Wael Abdelrazek Abdelaal Mohamed - 222101121

"""AIE425 Section 2 Part 2: Item-Based CF reliability and prediction stability.

Implements adjusted-cosine item similarity, overlap significance weighting,
20 train-selected target items (10 popular + 10 infrequent), validation tuning,
and a paired test comparison against the best user-based CF configuration.

Run from project root:
    py -m section2_neighborhood_cf.item_based.item_based_cf

No dense user-item matrix or full item-item matrix is constructed. Similarities
are computed only for the 20 target items against the sparse item-user matrix.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from utils import config as C
from utils.data_loader import get_split, get_logger
from utils.target_users import select_target_users
from utils.similarity import UserSimilarityEngine, build_neighborhoods
from utils.prediction import get_user_means, predict_pairs
from utils.metrics import compute_metrics, common_pair_metrics

LOG = get_logger("item_based_cf")
OUT = Path(__file__).resolve().parents[2] / "results" / "section2_item_based_cf"
BETA_VALUES = tuple(C.BETAS)
K_VALUES = tuple(C.K_VALUES)
MIN_COMMON = 1  # Same minimum-overlap eligibility convention as mean-centered cosine in utils/config.py
N_POPULAR = 10
N_INFREQUENT = 10
TOP_N = 10
EPS = 1e-12


def save_json(obj, path):
    def clean(x):
        if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)): return [clean(v) for v in x]
        if isinstance(x, np.ndarray): return clean(x.tolist())
        if isinstance(x, (np.integer,)): return int(x)
        if isinstance(x, (np.floating, float)):
            x = float(x); return x if np.isfinite(x) else None
        if isinstance(x, (np.bool_, bool)): return bool(x)
        return x
    with open(path, "w", encoding="utf-8") as f:
        json.dump(clean(obj), f, indent=2, allow_nan=False)


def select_target_items(R_train, n_popular=N_POPULAR, n_infrequent=N_INFREQUENT):
    """Select item IDs using TRAIN item counts only; ties use internal item index."""
    counts = np.asarray((R_train > 0).sum(axis=0)).ravel().astype(np.int64)
    eligible = np.flatnonzero(counts > 0)
    if len(eligible) < n_popular + n_infrequent:
        raise ValueError("Not enough rated items to select 20 target items.")
    order = eligible[np.lexsort((eligible, counts[eligible]))]
    low = order[:n_infrequent]
    high = order[-n_popular:][::-1]
    chosen = np.concatenate([high, low]).astype(np.int64)
    if len(np.unique(chosen)) != n_popular + n_infrequent:
        raise RuntimeError("Target item selection produced duplicates.")
    return pd.DataFrame({
        "item_idx": chosen,
        "item_id": np.nan,
        "activity_group": ["popular"] * n_popular + ["infrequent"] * n_infrequent,
        "train_rating_count": counts[chosen],
        "selection_source": "train_only",
    })


def build_adjusted_item_similarity(R_train, target_item_ids):
    """Adjusted cosine similarities for target items against all items.

    User-mean-centered ratings are used. The item-item dot products and norms
    are calculated from sparse matrices. Returned arrays are (n_target, n_items).
    """
    start = time.perf_counter()
    R = sp.csr_matrix(R_train, dtype=np.float64)
    user_means = get_user_means(R)
    coo = R.tocoo(copy=True)
    centered = coo.data - user_means[coo.row]
    centered_R = sp.csr_matrix((centered, (coo.row, coo.col)), shape=R.shape)
    centered_R.eliminate_zeros()
    item_users = centered_R.T.tocsr()
    binary_item_users = (R.T > 0).astype(np.float64).tocsr()
    norms = np.sqrt(np.asarray(item_users.multiply(item_users).sum(axis=1)).ravel())

    sims = np.full((len(target_item_ids), R.shape[1]), np.nan, dtype=np.float64)
    overlaps = np.zeros((len(target_item_ids), R.shape[1]), dtype=np.int32)
    for row, item in enumerate(target_item_ids):
        dot = (item_users.getrow(int(item)) @ item_users.T).toarray().ravel()
        common = (binary_item_users.getrow(int(item)) @ binary_item_users.T).toarray().ravel()
        den = norms[int(item)] * norms
        valid = den > EPS
        sims[row, valid] = dot[valid] / den[valid]
        overlaps[row] = common.astype(np.int32)
        sims[row, int(item)] = np.nan
        overlaps[row, int(item)] = 0
    elapsed = time.perf_counter() - start
    return sims, overlaps, user_means, {
        "similarity_build_seconds": float(elapsed),
        "n_target_items": int(len(target_item_ids)),
        "n_candidate_items": int(R.shape[1]),
        "similarity_matrix_shape": [int(len(target_item_ids)), int(R.shape[1])],
    }


def make_item_neighbors(sim, overlap, target_items, beta, k, min_common):
    """Top-k positive adjusted-cosine neighbors, optionally discounted."""
    result = {}
    for row, item in enumerate(target_items):
        raw = sim[row]
        ncom = overlap[row]
        eligible = np.isfinite(raw) & (raw > 0) & (ncom >= min_common)
        discounted = raw.copy()
        discounted[eligible] *= np.minimum(1.0, ncom[eligible] / float(beta))
        eligible &= np.isfinite(discounted) & (discounted > 0)
        ids = np.flatnonzero(eligible)
        order = np.lexsort((ids, -discounted[ids]))
        chosen = ids[order[:k]]
        result[int(item)] = {
            "ids": chosen.astype(np.int64),
            "raw": raw[chosen].astype(float),
            "discounted": discounted[chosen].astype(float),
            "overlap": ncom[chosen].astype(np.int32),
        }
    return result


def predict_item_pairs(R_train, means, users, items, actual, item_neighbors, clip=False):
    """Adjusted item-based prediction using a target user's rated neighbor items."""
    R = sp.csr_matrix(R_train, dtype=np.float64)
    users = np.asarray(users, dtype=np.int64)
    items = np.asarray(items, dtype=np.int64)
    actual = np.asarray(actual, dtype=float)
    preds = np.full(len(users), np.nan, dtype=float)
    used = np.zeros(len(users), dtype=np.int32)
    den_out = np.zeros(len(users), dtype=float)
    status = np.full(len(users), "no_similar_items", dtype=object)
    # Group by requested target item so the same neighbor list is reused.
    for target_item in np.unique(items):
        pos = np.flatnonzero(items == target_item)
        neigh = item_neighbors.get(int(target_item))
        if neigh is None or len(neigh["ids"]) == 0:
            continue
        neighbor_items = neigh["ids"]
        weights = neigh["discounted"]
        block = R[users[pos]][:, neighbor_items].toarray()
        rated = block > 0
        residuals = block - means[users[pos], None]
        residuals[~rated] = 0.0
        numerator = residuals @ weights
        denominator = rated.astype(float) @ np.abs(weights)
        ok = denominator > EPS
        local = np.full(len(pos), np.nan, dtype=float)
        local[ok] = means[users[pos[ok]]] + numerator[ok] / denominator[ok]
        if clip:
            local[ok] = np.clip(local[ok], C.RATING_MIN, C.RATING_MAX)
        preds[pos] = local
        used[pos] = rated.sum(axis=1).astype(np.int32)
        den_out[pos] = denominator
        status[pos] = np.where(ok, "ok", "no_neighbor_rated_item")
    return pd.DataFrame({"user": users, "item": items, "actual": actual,
                         "pred": preds, "status": status,
                         "n_used": used, "den": den_out})


def user_cf_predictions(R_fit, target_users, users, items, actual, beta, k):
    """Reference user-based CF prediction on exactly the supplied pairs."""
    means = get_user_means(R_fit)
    engine = UserSimilarityEngine(R_fit)
    sim_results = engine.compute(
        R_fit[target_users],
        target_users,
        methods=(C.SIM_MC_COSINE,),
        chunk=10,
    )
    # UserSimilarityEngine.compute returns {method_name: SimResult};
    # build_neighborhoods expects the SimResult itself, not the dictionary.
    sim_result = sim_results[C.SIM_MC_COSINE]
    neighborhoods = build_neighborhoods(sim_result, k=k, beta=beta)
    return predict_pairs(R_fit, means, users, items, actual, neighborhoods, clip=False)


def evaluate_grid(R_fit, target_items, users, items, actual, sim, overlap, means):
    rows = []
    for beta in BETA_VALUES:
        for k in K_VALUES:
            neighbors = make_item_neighbors(sim, overlap, target_items, beta, k, MIN_COMMON)
            pred = predict_item_pairs(R_fit, means, users, items, actual, neighbors)
            metrics = compute_metrics(actual, pred.pred.to_numpy())
            rows.append({"min_common": MIN_COMMON, "beta": beta, "k": k, **metrics})
    return pd.DataFrame(rows)


def build_top10_tables(sim, overlap, target_items, item_frame, beta, min_common):
    rows = []
    for row, target in enumerate(target_items):
        ids = np.flatnonzero(np.isfinite(sim[row]) & (sim[row] > 0) & (overlap[row] >= min_common))
        raw_order = ids[np.lexsort((ids, -sim[row, ids]))][:TOP_N]
        discounted = sim[row].copy()
        discounted[ids] *= np.minimum(1.0, overlap[row, ids] / float(beta))
        disc_order = ids[np.lexsort((ids, -discounted[ids]))][:TOP_N]
        for rank, cand in enumerate(raw_order, 1):
            rows.append({"target_item_idx": int(target), "candidate_item_idx": int(cand),
                         "rank": rank, "similarity_raw": float(sim[row, cand]),
                         "common_raters": int(overlap[row, cand]), "list_type": "before_discount"})
        for rank, cand in enumerate(disc_order, 1):
            rows.append({"target_item_idx": int(target), "candidate_item_idx": int(cand),
                         "rank": rank, "similarity_raw": float(sim[row, cand]),
                         "similarity_discounted": float(discounted[cand]),
                         "common_raters": int(overlap[row, cand]), "list_type": "after_discount"})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    split = get_split()
    targets = select_target_users(split)
    target_user_ids = targets.user_idx.to_numpy(dtype=np.int64)
    R_sub = split.matrix("subtrain")
    target_items_df = select_target_items(R_sub)
    target_items = target_items_df.item_idx.to_numpy(dtype=np.int64)
    target_items_df["item_id"] = split.item_ids[target_items]
    target_items_df.to_csv(OUT / "target_items.csv", index=False)

    # Validation tuning on SUBTRAIN fit and validation labels only.
    val_u, val_i, val_r = split.pairs("val")
    val_mask = np.isin(val_u, target_user_ids) & np.isin(val_i, target_items)
    val_u, val_i, val_r = val_u[val_mask], val_i[val_mask], val_r[val_mask]
    if len(val_u) == 0:
        raise RuntimeError("No validation observations for selected target users/items; inspect cohort and split.")
    sim_sub, ov_sub, means_sub, cost_sub = build_adjusted_item_similarity(R_sub, target_items)
    grid = evaluate_grid(R_sub, target_items, val_u, val_i, val_r, sim_sub, ov_sub, means_sub)
    grid.to_csv(OUT / "validation_grid.csv", index=False)
    eligible = grid[grid.n_predicted > 0].copy()
    if eligible.empty:
        raise RuntimeError("Item-based validation produced no predictions for any configuration.")
    # Primary selection: lowest validation MAE; tie-break higher coverage, then lower k/beta.
    selected = eligible.sort_values(["mae", "coverage_pct", "k", "beta"],
                                    ascending=[True, False, True, True]).iloc[0]
    beta, k, min_common = int(selected.beta), int(selected.k), int(selected.min_common)

    # Refit on full TRAIN, then evaluate TEST once on identical eligible pairs.
    R_train = split.matrix("train")
    test_u, test_i, test_r = split.pairs("test")
    test_mask = np.isin(test_u, target_user_ids) & np.isin(test_i, target_items)
    test_u, test_i, test_r = test_u[test_mask], test_i[test_mask], test_r[test_mask]
    sim_train, ov_train, means_train, cost_train = build_adjusted_item_similarity(R_train, target_items)
    item_neighborhood_start = time.perf_counter()
    item_neighbors = make_item_neighbors(sim_train, ov_train, target_items, beta, k, min_common)
    item_neighborhood_seconds = time.perf_counter() - item_neighborhood_start
    item_prediction_start = time.perf_counter()
    item_pred = predict_item_pairs(R_train, means_train, test_u, test_i, test_r, item_neighbors)
    item_prediction_seconds = time.perf_counter() - item_prediction_start
    item_pred["user_id"] = split.user_ids[item_pred.user.to_numpy(dtype=np.int64)]
    item_pred["movie_id"] = split.item_ids[item_pred.item.to_numpy(dtype=np.int64)]
    item_pred.to_csv(OUT / "item_based_test_predictions.csv", index=False)
    item_metrics = compute_metrics(test_r, item_pred.pred.to_numpy())

    # Paired user-CF baseline on precisely the same test user-item observations.
    best_user = C.load_best_config()
    user_beta = int(best_user.get("beta", 40))
    user_k = int(best_user.get("k", 40))
    user_method = best_user.get("similarity", C.SIM_MC_COSINE)
    if user_method != C.SIM_MC_COSINE:
        raise ValueError("Shared user-CF reference currently expects mean_centered_cosine.")
    user_pred = user_cf_predictions(R_train, target_user_ids, test_u, test_i, test_r, user_beta, user_k)
    user_pred["user_id"] = split.user_ids[user_pred.user.to_numpy(dtype=np.int64)]
    user_pred["movie_id"] = split.item_ids[user_pred.item.to_numpy(dtype=np.int64)]
    user_pred.to_csv(OUT / "user_based_paired_test_predictions.csv", index=False)
    user_metrics = compute_metrics(test_r, user_pred.pred.to_numpy())
    comparison = pd.DataFrame([
        {"method": "item_based_adjusted_cosine", **item_metrics},
        {"method": "user_based_mean_centered_cosine", **user_metrics},
    ])
    comparison.to_csv(OUT / "paired_test_comparison.csv", index=False)
    common = common_pair_metrics(test_r, {
        "item_based_adjusted_cosine": item_pred.pred.to_numpy(),
        "user_based_mean_centered_cosine": user_pred.pred.to_numpy(),
    })
    common.to_csv(OUT / "paired_common_pair_metrics.csv", index=False)

    # Integration benchmark for Section 3 Part 4: evaluate item-CF on the
    # complete fixed 30-target-user TEST pair set, not only the 20 case-study
    # items. Similarities are computed only for distinct requested test items.
    all_target_test_u, all_target_test_i, all_target_test_r = split.pairs("test")
    keep_all = np.isin(all_target_test_u, target_user_ids)
    all_target_test_u = all_target_test_u[keep_all]
    all_target_test_i = all_target_test_i[keep_all]
    all_target_test_r = all_target_test_r[keep_all]
    integration_items = np.unique(all_target_test_i).astype(np.int64)
    sim_all, ov_all, means_all, cost_all = build_adjusted_item_similarity(
        R_train, integration_items
    )
    all_item_neighborhood_start = time.perf_counter()
    all_item_neighbors = make_item_neighbors(
        sim_all, ov_all, integration_items, beta, k, min_common
    )
    all_item_neighborhood_seconds = time.perf_counter() - all_item_neighborhood_start
    all_item_prediction_start = time.perf_counter()
    all_item_pred = predict_item_pairs(
        R_train, means_all, all_target_test_u, all_target_test_i,
        all_target_test_r, all_item_neighbors
    )
    all_item_prediction_seconds = time.perf_counter() - all_item_prediction_start
    all_item_pred["user_id"] = split.user_ids[all_item_pred.user.to_numpy(dtype=np.int64)]
    all_item_pred["movie_id"] = split.item_ids[all_item_pred.item.to_numpy(dtype=np.int64)]
    all_item_pred.to_csv(OUT / "item_based_all_target_test_predictions.csv", index=False)
    all_item_metrics = compute_metrics(all_target_test_r, all_item_pred.pred.to_numpy())
    all_user_pred = user_cf_predictions(
        R_train, target_user_ids, all_target_test_u, all_target_test_i,
        all_target_test_r, user_beta, user_k
    )
    all_user_pred["user_id"] = split.user_ids[all_user_pred.user.to_numpy(dtype=np.int64)]
    all_user_pred["movie_id"] = split.item_ids[all_user_pred.item.to_numpy(dtype=np.int64)]
    all_user_pred.to_csv(OUT / "user_based_all_target_test_predictions.csv", index=False)
    all_user_metrics = compute_metrics(all_target_test_r, all_user_pred.pred.to_numpy())
    integration_common = common_pair_metrics(all_target_test_r, {
        "item_based_adjusted_cosine": all_item_pred.pred.to_numpy(),
        "user_based_mean_centered_cosine": all_user_pred.pred.to_numpy(),
    })
    integration_common.to_csv(OUT / "all_target_common_pair_metrics.csv", index=False)

    # Case studies: raw vs significance-discounted top-10 similar-item lists.
    top10 = build_top10_tables(sim_train, ov_train, target_items, target_items_df, beta, min_common)
    top10["target_movie_id"] = split.item_ids[top10.target_item_idx.to_numpy(dtype=np.int64)]
    top10["candidate_movie_id"] = split.item_ids[top10.candidate_item_idx.to_numpy(dtype=np.int64)]
    top10.to_csv(OUT / "top10_item_neighbors_before_after_discount.csv", index=False)
    # Popularity stratification of discount impact.
    item_group = dict(zip(target_items_df.item_idx, target_items_df.activity_group))
    top10["target_activity_group"] = top10.target_item_idx.map(item_group)
    top10.to_csv(OUT / "top10_item_neighbors_before_after_discount.csv", index=False)
    stability_rows = []
    for row, target in enumerate(target_items):
        eligible_ids = np.flatnonzero(
            np.isfinite(sim_train[row]) & (sim_train[row] > 0) & (ov_train[row] >= min_common)
        )
        raw_order = eligible_ids[np.lexsort((eligible_ids, -sim_train[row, eligible_ids]))][:TOP_N]
        discounted_values = sim_train[row].copy()
        discounted_values[eligible_ids] *= np.minimum(1.0, ov_train[row, eligible_ids] / float(beta))
        disc_order = eligible_ids[np.lexsort((eligible_ids, -discounted_values[eligible_ids]))][:TOP_N]
        union = set(raw_order.tolist())
        overlap_n = len(union.intersection(disc_order.tolist()))
        stability_rows.append({
            "target_item_idx": int(target),
            "activity_group": item_group[int(target)],
            "raw_top10_count": int(len(raw_order)),
            "discounted_top10_count": int(len(disc_order)),
            "neighbors_retained": int(overlap_n),
            "neighbors_replaced_pct": float(100 * (1 - overlap_n / len(raw_order))) if len(raw_order) else np.nan,
            "mean_raw_top10_similarity": float(np.nanmean(sim_train[row, raw_order])) if len(raw_order) else np.nan,
            "mean_common_raters_raw_top10": float(np.mean(ov_train[row, raw_order])) if len(raw_order) else np.nan,
        })
    stability = pd.DataFrame(stability_rows)
    stability.to_csv(OUT / "item_neighbor_stability_by_target.csv", index=False)
    stability.groupby("activity_group", as_index=False).agg(
        mean_neighbors_replaced_pct=("neighbors_replaced_pct", "mean"),
        mean_common_raters=("mean_common_raters_raw_top10", "mean"),
        n_target_items=("target_item_idx", "count"),
    ).to_csv(OUT / "discount_impact_by_popularity.csv", index=False)

    differences = item_pred[["user", "item", "actual", "pred"]].merge(
        user_pred[["user", "item", "pred"]], on=["user", "item"],
        suffixes=("_item", "_user"), how="inner"
    )
    differences["absolute_prediction_difference"] = (
        differences.pred_item - differences.pred_user
    ).abs()
    differences.sort_values("absolute_prediction_difference", ascending=False).to_csv(
        OUT / "prediction_difference_cases.csv", index=False
    )

    summary = {
        "experiment": "Section 2 Part 2 - Item-Based CF Reliability and Prediction Stability",
        "seed": C.SEED,
        "protocol": {"validation_fit": "subtrain", "validation_labels": "validation",
                     "test_fit": "train", "test_evaluated_once": True,
                     "target_users": int(len(target_user_ids)),
                     "target_items": int(len(target_items)),
                     "target_item_selection": "10 most-rated + 10 least-rated items by SUBTRAIN counts",
                     "test_pairs_are_identical_for_item_and_user_methods": True,
                     "mae_rmse_on_successful_predictions_only": True,
                     "coverage_reported_separately": True},
        "selected_item_configuration": {"beta": beta, "k": k, "min_common": min_common,
                                         "selection_metric": "lowest validation MAE; tie-break higher coverage"},
        "validation_selected_metrics": {k_: (float(selected[k_]) if pd.notna(selected[k_]) else None)
                                         for k_ in ["mae", "rmse", "coverage_pct", "n_requested", "n_predicted"]},
        "test_stage_timings_20_target_items": {"similarity_build_seconds": cost_train["similarity_build_seconds"],
                                               "neighborhood_build_seconds": float(item_neighborhood_seconds),
                                               "prediction_seconds": float(item_prediction_seconds)},
        "test_metrics": {"item_based_20_target_items": item_metrics, "user_based_paired_20_target_items": user_metrics,
                         "item_based_all_target_test_pairs": all_item_metrics,
                         "user_based_all_target_test_pairs": all_user_metrics},
        "integration_benchmark": {"n_target_test_pairs": int(len(all_target_test_u)),
                                  "n_distinct_test_items": int(len(integration_items)),
                                  "item_similarity_build": cost_all,
                                  "neighborhood_build_seconds": float(all_item_neighborhood_seconds),
                                  "prediction_seconds": float(all_item_prediction_seconds),
                                  "same_test_pairs_for_item_and_user_methods": True,
                                  "common_pair_metrics": integration_common.to_dict(orient="records")},
        "paired_common_pair_metrics": common.to_dict(orient="records"),
        "user_based_reference_config": {"similarity": user_method, "beta": user_beta, "k": user_k,
                                         "source": best_user.get("source", "unknown")},
        "similarity_build": {"subtrain": cost_sub, "train": cost_train},
        "limitations": ["Test comparisons are restricted to test observations from the 30 target users and 20 selected target items.",
                        "Target items are selected from training counts only.",
                        "The item similarity computation stores only a 20-by-number-of-items target similarity block, not a full item-item matrix."],
    }
    save_json(summary, OUT / "experiment_summary.json")
    # Evidence-linked short answers for the four analytical questions.
    common_item = common.loc[common.method == "item_based_adjusted_cosine"]
    common_user = common.loc[common.method == "user_based_mean_centered_cosine"]
    item_common_mae = float(common_item.iloc[0].mae) if not common_item.empty else float("nan")
    user_common_mae = float(common_user.iloc[0].mae) if not common_user.empty else float("nan")
    answers = f"""# Section 2 Part 2 — Analytical Questions (Q2.9–Q2.12)


**Q2.9 Why is user-mean centering appropriate when calculating adjusted cosine similarity between items?**

Adjusted cosine subtracts each user's training-set mean before comparing item rating vectors. This reduces user-scale bias (some users systematically rate high or low) and makes the similarity reflect whether the same users rate both items above or below their own baselines.

**Q2.10 Can two items have strongly positive adjusted cosine similarity even when their average ratings are substantially different?**

Yes. Adjusted cosine measures co-variation of user-centered deviations, not similarity of raw item means. Two items can have different average ratings but still receive above- or below-usual ratings from the same users, producing positive adjusted cosine.

**Q2.11 Why might item-based CF provide more stable recommendations while still producing inaccurate predictions for particular users?**

Item-item relationships can be reused across users and are not rebuilt from each target user's nearest-neighbor ranking, which can improve recommendation-list stability. However, a particular user may have rated too few of the target item's similar items, or their preferences may differ from the population-level item relationship. The saved `item_neighbor_stability_by_target.csv` and `prediction_difference_cases.csv` provide dataset-specific evidence.

**Q2.12 If item-based CF achieves lower MAE but substantially lower coverage than user-based CF, can it automatically be considered better?**

No. MAE is conditional on successful predictions, while coverage measures the fraction of requested pairs that receive predictions. A lower MAE with substantially lower coverage may reflect selective prediction on easier pairs. Compare both methods on their common successfully predicted pairs as well as reporting overall coverage. In this run, the common-pair MAEs are item-based={item_common_mae:.4f} and user-based={user_common_mae:.4f}; the full metrics are in `paired_test_comparison.csv`.

## Selected configuration

- beta={beta}
- neighborhood size k={k}
- minimum common raters={min_common}
- Validation selection criterion: lowest validation MAE; tie-break higher coverage.

"""
    (OUT / "Q2_9_to_Q2_12_answers.md").write_text(answers, encoding="utf-8")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
