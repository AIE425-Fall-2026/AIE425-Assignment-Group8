# Course: AIE425 - Intelligent Recommender Systems (Fall 2026-2027)
# Assignment: Neighborhood-Based Collaborative Filtering and Clustering-Based CF
# Group: 8
# Group Members:
# 1. Mostafa Karam Yehia - 222101620
# 2. Mohamed Mahmoud Ghalwash - 222101431
# 3. Amr Wael Abdelrazek Abdelaal Mohamed - 222101121

"""
Course: AIE425 – Intelligent Recommender Systems (Fall 2026-2027)
Assignment: Neighborhood-Based Collaborative Filtering and Clustering-Based CF
Assigned Section: Section 2 – Part 1: User-Based Collaborative Filtering

File: section2_neighborhood_cf/user_based/cs3_neighborhood_size.py

CS3 - Effect of Neighborhood Size

Experimental protocol:
1. Use the fixed MovieLens 10M split.
2. Use the same 30 target users selected for CS1 and CS2.
3. Use mean-centered cosine similarity.
4. Apply the beta selected in CS2 (beta = 40).
5. Evaluate K = 5, 10, 20, 40 on validation data.
6. Select K using the lowest validation MAE.
7. Refit on the full training set and evaluate the selected K once on test.

MAE and RMSE are calculated only on successfully predicted pairs.
Prediction coverage is reported separately.
"""

import json
import time

import numpy as np
import pandas as pd

from utils import config as C
from utils.data_loader import get_split, get_logger
from utils.target_users import select_target_users, target_pairs
from utils.similarity import UserSimilarityEngine, build_neighborhoods
from utils.prediction import get_user_means, predict_pairs
from utils.metrics import compute_metrics, per_user_metrics


log = get_logger("cs3_neighborhood_size")

# ---------------------------------------------------------
# EXPERIMENT SETTINGS
# ---------------------------------------------------------

METHOD = C.SIM_MC_COSINE
BETA = 40
K_VALUES = tuple(C.K_VALUES)

OUTPUT_DIR = C.OUT_S2_CS3


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def evaluate_k_values(R, means, similarity_result,
                      target_idx, val_u, val_i, val_r):
    """
    Evaluate each neighborhood size on the same validation pairs.
    Similarities are computed once and reused for every K.
    """

    rows = []
    predictions_by_k = {}
    neighborhoods_by_k = {}

    for k in K_VALUES:
        print(f"\nEvaluating K = {k}...")

        neighborhoods = build_neighborhoods(
            similarity_result,
            k=k,
            beta=BETA
        )

        pred_df = predict_pairs(
            R=R,
            means=means,
            test_u=val_u,
            test_i=val_i,
            test_r=val_r,
            neighborhoods=neighborhoods,
            clip=False
        )

        metrics = compute_metrics(
            pred_df["actual"].to_numpy(),
            pred_df["pred"].to_numpy()
        )

        rows.append({
            "k": int(k),
            **metrics
        })

        predictions_by_k[k] = pred_df
        neighborhoods_by_k[k] = neighborhoods

        print(
            f"MAE={metrics['mae']:.4f}, "
            f"RMSE={metrics['rmse']:.4f}, "
            f"Coverage={metrics['coverage_pct']:.2f}% "
            f"({metrics['n_predicted']}/{metrics['n_requested']})"
        )

    return (
        pd.DataFrame(rows),
        predictions_by_k,
        neighborhoods_by_k
    )


def save_predictions(pred_df, split, targets, path):
    """Save predictions with original MovieLens user/item IDs."""

    out = pred_df.copy()

    out["user_idx"] = out["user"].astype(int)
    out["item_idx"] = out["item"].astype(int)

    out["user_id"] = split.user_ids[out["user_idx"].to_numpy()]
    out["item_id"] = split.item_ids[out["item_idx"].to_numpy()]

    group_map = dict(
        zip(targets["user_idx"], targets["group"])
    )
    out["activity_group"] = out["user_idx"].map(group_map)

    out.to_csv(path, index=False)


def save_neighbor_details(neighborhoods, split, targets, k, path):
    """Save the selected neighbor lists using original MovieLens IDs."""

    group_map = dict(
        zip(targets["user_idx"], targets["group"])
    )

    rows = []

    for target_idx, nb in neighborhoods.items():
        for rank, (neighbor_idx, similarity, common) in enumerate(
            zip(nb.ids, nb.sims, nb.n_common),
            start=1
        ):
            rows.append({
                "target_user_idx": int(target_idx),
                "target_user_id": int(split.user_ids[target_idx]),
                "activity_group": group_map.get(target_idx),
                "k": int(k),
                "neighbor_rank": int(rank),
                "neighbor_user_idx": int(neighbor_idx),
                "neighbor_user_id": int(split.user_ids[neighbor_idx]),
                "discounted_similarity": float(similarity),
                "original_similarity": float(nb.orig_sims[rank - 1]),
                "n_common_items": int(common)
            })

    pd.DataFrame(rows).to_csv(path, index=False)


# ---------------------------------------------------------
# MAIN EXPERIMENT
# ---------------------------------------------------------

def main():

    start_time = time.perf_counter()

    C.ensure_dirs()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 65)
    print("CS3 - EFFECT OF NEIGHBORHOOD SIZE")
    print("=" * 65)

    print(f"Similarity method: {METHOD}")
    print(f"Significance discount beta: {BETA}")
    print(f"Neighborhood sizes: {K_VALUES}")

    # -----------------------------------------------------
    # LOAD FIXED DATA AND TARGET USERS
    # -----------------------------------------------------

    split = get_split(force=False)

    targets = select_target_users(split, force=False)
    target_idx = targets["user_idx"].to_numpy(dtype=int)

    if len(target_idx) != C.N_TARGET_USERS:
        raise ValueError(
            f"Expected {C.N_TARGET_USERS} target users, "
            f"but found {len(target_idx)}."
        )

    print(f"\nTarget users: {len(target_idx)}")
    print("Activity groups:")
    print(targets["group"].value_counts().to_string())

    # -----------------------------------------------------
    # PART A - VALIDATION
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("PART A - VALIDATION")
    print("=" * 65)

    R_subtrain = split.matrix("subtrain")

    val_u, val_i, val_r = target_pairs(
        split,
        "val",
        target_idx
    )

    print(f"Subtrain matrix: {R_subtrain.shape}")
    print(f"Target-user validation pairs: {len(val_u)}")

    # Fit similarity engine using subtrain only.
    val_engine = UserSimilarityEngine(R_subtrain)

    val_similarity = val_engine.compute(
        R_targets=R_subtrain[target_idx],
        target_ids=target_idx,
        methods=(METHOD,)
    )[METHOD]

    val_means = get_user_means(R_subtrain)

    # Evaluate every K using exactly the same validation pairs.
    (
        validation_results,
        validation_predictions,
        validation_neighborhoods
    ) = evaluate_k_values(
        R=R_subtrain,
        means=val_means,
        similarity_result=val_similarity,
        target_idx=target_idx,
        val_u=val_u,
        val_i=val_i,
        val_r=val_r
    )

    # -----------------------------------------------------
    # SELECT BEST K USING VALIDATION ONLY
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("VALIDATION NEIGHBORHOOD SIZE COMPARISON")
    print("=" * 65)

    print(
        validation_results.round(C.DISPLAY_DECIMALS).to_string(index=False)
    )

    valid_results = validation_results.dropna(subset=["mae"])

    if valid_results.empty:
        raise RuntimeError(
            "No K value produced validation predictions. "
            "Cannot select a neighborhood size."
        )

    # Lowest MAE; ties -> lowest RMSE; then highest coverage.
    ranked = valid_results.sort_values(
        by=["mae", "rmse", "coverage_pct", "k"],
        ascending=[True, True, False, True],
        kind="mergesort"
    )

    best_k = int(ranked.iloc[0]["k"])

    print("\nSelected neighborhood size:", best_k)
    print("Selection criterion: lowest validation MAE")
    print("Tie-breakers: lowest validation RMSE, highest coverage")

    # Save validation results.
    validation_results.to_csv(
        OUTPUT_DIR / "validation_k_comparison.csv",
        index=False
    )

    for k, pred_df in validation_predictions.items():
        save_predictions(
            pred_df,
            split,
            targets,
            OUTPUT_DIR / f"validation_predictions_k{k}.csv"
        )

    # Save the validation-selected K and the already selected CS2 beta.
    selected_config = {
        "similarity": METHOD,
        "beta": int(BETA),
        "k": int(best_k),
        "source": "validation",
        "cs3_k_selection_metric": "validation_mae"
    }

    C.save_best_config(selected_config)

    print("\nSelected configuration saved:")
    print(selected_config)

    # -----------------------------------------------------
    # PART B - FINAL TEST EVALUATION
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("PART B - FINAL TEST EVALUATION")
    print("=" * 65)

    # Refit on the full 80% training set.
    R_train = split.matrix("train")

    test_u, test_i, test_r = target_pairs(
        split,
        "test",
        target_idx
    )

    print(f"Full training matrix: {R_train.shape}")
    print(f"Target-user test pairs: {len(test_u)}")

    test_engine = UserSimilarityEngine(R_train)

    test_similarity = test_engine.compute(
        R_targets=R_train[target_idx],
        target_ids=target_idx,
        methods=(METHOD,)
    )[METHOD]

    test_means = get_user_means(R_train)

    # Build the selected neighborhood using full training data.
    final_neighborhoods = build_neighborhoods(
        test_similarity,
        k=best_k,
        beta=BETA
    )

    # Evaluate selected configuration on test exactly once.
    test_predictions = predict_pairs(
        R=R_train,
        means=test_means,
        test_u=test_u,
        test_i=test_i,
        test_r=test_r,
        neighborhoods=final_neighborhoods,
        clip=False
    )

    test_metrics = compute_metrics(
        test_predictions["actual"].to_numpy(),
        test_predictions["pred"].to_numpy()
    )

    test_summary = {
        "similarity": METHOD,
        "beta": int(BETA),
        "selected_k": int(best_k),
        **test_metrics
    }

    print("\nSelected K test metrics:")
    print(
        pd.DataFrame([test_summary])
        .round(C.DISPLAY_DECIMALS)
        .to_string(index=False)
    )

    # -----------------------------------------------------
    # PER-USER TEST METRICS
    # -----------------------------------------------------

    per_user = per_user_metrics(
        users=test_predictions["user"].to_numpy(),
        actual=test_predictions["actual"].to_numpy(),
        predicted=test_predictions["pred"].to_numpy()
    )

    per_user["user_id"] = split.user_ids[
        per_user["user"].to_numpy(dtype=int)
    ]

    per_user = per_user.merge(
        targets[["user_idx", "group"]],
        left_on="user",
        right_on="user_idx",
        how="left"
    )

    per_user = per_user.drop(columns=["user_idx"])

    per_user.to_csv(
        OUTPUT_DIR / "selected_k_test_per_user_metrics.csv",
        index=False
    )

    # -----------------------------------------------------
    # SAVE FINAL OUTPUTS
    # -----------------------------------------------------

    save_predictions(
        test_predictions,
        split,
        targets,
        OUTPUT_DIR / "selected_k_test_predictions.csv"
    )

    save_neighbor_details(
        final_neighborhoods,
        split,
        targets,
        best_k,
        OUTPUT_DIR / "selected_k_neighbor_details.csv"
    )

    pd.DataFrame([test_summary]).to_csv(
        OUTPUT_DIR / "selected_k_test_metrics.csv",
        index=False
    )

    with open(
        OUTPUT_DIR / "experiment_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            {
                "experiment": "CS3 - Effect of Neighborhood Size",
                "similarity": METHOD,
                "beta_from_cs2": int(BETA),
                "tested_k_values": list(K_VALUES),
                "selected_k": int(best_k),
                "selection_source": "validation",
                "selection_metric": "MAE",
                "validation_results": validation_results.to_dict(
                    orient="records"
                ),
                "final_test_results": test_summary,
                "target_users": int(len(target_idx)),
                "validation_pairs": int(len(val_u)),
                "test_pairs": int(len(test_u))
            },
            file,
            indent=4
        )

    # -----------------------------------------------------
    # COMPLETION
    # -----------------------------------------------------

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 65)
    print("CS3 COMPLETED")
    print("=" * 65)

    print(f"Selected K: {best_k}")
    print(f"Beta: {BETA}")
    print(f"Test MAE: {test_metrics['mae']:.4f}")
    print(f"Test RMSE: {test_metrics['rmse']:.4f}")
    print(f"Test coverage: {test_metrics['coverage_pct']:.2f}%")
    print(f"Elapsed time: {elapsed:.2f} seconds")
    print(f"\nResults saved in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
