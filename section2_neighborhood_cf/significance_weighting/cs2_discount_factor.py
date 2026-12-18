# Course: AIE425 - Intelligent Recommender Systems (Fall 2026-2027)
# Assignment: Neighborhood-Based Collaborative Filtering and Clustering-Based CF
# Group: 8
# Group Members:
# 1. Mostafa Karam Yehia - 222101620
# 2. Mohamed Mahmoud Ghalwash - 222101431
# 3. Amr Wael Abdelrazek Abdelaal Mohamed - 222101121

"""
CS2: Significance Weighting / Discount Factor

Extends the original CS2 experiment to all required user-user similarities:
raw cosine, mean-centered cosine, and Pearson.

The original CS2 outputs and shared best_config_section2.json are not
overwritten. New files are written to:
    results/section2_significance_weighting_cs2/all_methods/
(or the existing configured CS2 output directory, under all_methods/).

The fixed train/validation/test split and target-user selection are reused.
"""

import numpy as np
import pandas as pd

from utils import config as C
from utils.data_loader import get_split
from utils.target_users import select_target_users, target_pairs
from utils.similarity import UserSimilarityEngine, build_neighborhoods
from utils.prediction import get_user_means, predict_pairs
from utils.metrics import compute_metrics


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

K = C.TOP_K_DEFAULT
METHODS = (
    C.SIM_RAW_COSINE,
    C.SIM_MC_COSINE,
    C.SIM_PEARSON,
)
BETAS = tuple(int(beta) for beta in C.BETAS)

# Keep all original CS2 outputs intact.
OUTPUT_DIR = C.OUT_S2_CS2 / "all_methods"


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def prediction_array(predictions):
    """Extract the prediction vector produced by predict_pairs."""
    if "pred" not in predictions.columns:
        raise KeyError(
            "predict_pairs output must contain a 'pred' column; "
            f"found: {predictions.columns.tolist()}"
        )
    return predictions["pred"].to_numpy(dtype=float)


def neighborhood_comparison(baseline, discounted, target_users, method, beta):
    """Measure top-k neighbor overlap and replacement for each target user."""
    rows = []

    for user in target_users:
        user = int(user)
        old_ids = set(baseline[user].ids.tolist())
        new_ids = set(discounted[user].ids.tolist())
        overlap = len(old_ids & new_ids)
        replaced = len(old_ids) - overlap

        rows.append({
            "method": method,
            "beta": int(beta),
            "user_idx": user,
            "baseline_neighbors": len(old_ids),
            "discounted_neighbors": len(new_ids),
            "overlap_count": overlap,
            "replaced_neighbors": replaced,
            "replacement_pct": (
                100.0 * replaced / len(old_ids) if old_ids else np.nan
            ),
        })

    return rows


def neighbor_details(neighborhoods, method, beta, original_user_ids):
    """Record selected top-k neighbors, similarities, and overlap counts."""
    rows = []

    for target_idx, neighborhood in neighborhoods.items():
        target_idx = int(target_idx)

        for rank, (neighbor_idx, discounted_sim, original_sim, n_common) in enumerate(
            zip(
                neighborhood.ids,
                neighborhood.sims,
                neighborhood.orig_sims,
                neighborhood.n_common,
            ),
            start=1,
        ):
            neighbor_idx = int(neighbor_idx)
            rows.append({
                "method": method,
                "beta": int(beta),
                "target_user_idx": target_idx,
                "target_user_id": int(original_user_ids[target_idx]),
                "rank": rank,
                "neighbor_idx": neighbor_idx,
                "neighbor_user_id": int(original_user_ids[neighbor_idx]),
                "original_similarity": float(original_sim),
                "discounted_similarity": float(discounted_sim),
                "n_common": int(n_common),
                "discount_factor": (
                    float(discounted_sim / original_sim)
                    if abs(original_sim) > 1e-12 else np.nan
                ),
            })

    return rows


def improved_worsened_examples(
    actual, baseline_predictions, selected_predictions, users, items, method, beta
):
    """Return the two strongest improvements and two strongest regressions."""
    baseline_predictions = np.asarray(baseline_predictions, dtype=float)
    selected_predictions = np.asarray(selected_predictions, dtype=float)
    actual = np.asarray(actual, dtype=float)

    common = np.isfinite(baseline_predictions) & np.isfinite(selected_predictions)
    positions = np.flatnonzero(common)

    if len(positions) == 0:
        return pd.DataFrame()

    baseline_error = np.abs(actual[positions] - baseline_predictions[positions])
    selected_error = np.abs(actual[positions] - selected_predictions[positions])
    improvement = baseline_error - selected_error

    rows = []
    for j, pos in enumerate(positions):
        rows.append({
            "method": method,
            "selected_beta": int(beta),
            "user_idx": int(users[pos]),
            "item_idx": int(items[pos]),
            "actual_rating": float(actual[pos]),
            "baseline_prediction": float(baseline_predictions[pos]),
            "selected_beta_prediction": float(selected_predictions[pos]),
            "baseline_absolute_error": float(baseline_error[j]),
            "selected_absolute_error": float(selected_error[j]),
            "error_improvement": float(improvement[j]),
            "outcome": (
                "improved" if improvement[j] > 1e-12
                else "worsened" if improvement[j] < -1e-12
                else "unchanged"
            ),
        })

    frame = pd.DataFrame(rows)
    improved = (
        frame[frame["outcome"] == "improved"]
        .sort_values("error_improvement", ascending=False)
        .head(2)
    )
    worsened = (
        frame[frame["outcome"] == "worsened"]
        .sort_values("error_improvement", ascending=True)
        .head(2)
    )
    return pd.concat([improved, worsened], ignore_index=True)


def validate_neighborhood_indices(neighborhoods, n_users):
    """Fail early if a neighbor index cannot index the sparse user matrix."""
    invalid = [
        int(idx)
        for neighborhood in neighborhoods.values()
        for idx in neighborhood.ids
        if int(idx) < 0 or int(idx) >= n_users
    ]
    if invalid:
        raise ValueError(
            "Invalid neighbor row indices detected: "
            f"{invalid[:10]}"
        )


def save_csv(frame, filename):
    """Save a result table in the dedicated new output directory."""
    frame.to_csv(OUTPUT_DIR / filename, index=False)


# ---------------------------------------------------------
# Main experiment
# ---------------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CS2 - SIGNIFICANCE WEIGHTING / DISCOUNT FACTOR")
    print("=" * 72)
    print(f"Methods: {METHODS}")
    print(f"Neighborhood size: {K}")
    print(f"Beta values: {BETAS}")
    print(f"Output directory: {OUTPUT_DIR.resolve()}")

    # Load the existing fixed split. Never force regeneration here.
    split = get_split(force=False)

    target_table = select_target_users(split, force=False)
    target_users = np.sort(
        target_table["user_idx"].to_numpy(dtype=np.int64)
    )

    if len(target_users) != C.N_TARGET_USERS:
        raise ValueError(
            f"Expected {C.N_TARGET_USERS} fixed target users, "
            f"found {len(target_users)}."
        )
    if len(np.unique(target_users)) != len(target_users):
        raise ValueError("Duplicate target users found.")

    R_subtrain = split.matrix("subtrain")
    val_u, val_i, val_r = target_pairs(split, "val", target_users)

    if len(val_r) == 0:
        raise RuntimeError("No target-user validation pairs were found.")

    print(f"\nTarget users: {len(target_users)}")
    print(f"Subtrain matrix: {R_subtrain.shape}")
    print(f"Validation pairs: {len(val_r):,}")

    # One engine computes all three methods from the same SUBTRAIN matrix.
    engine = UserSimilarityEngine(R_subtrain)
    similarity_results = engine.compute(
        R_targets=R_subtrain[target_users],
        target_ids=target_users,
        methods=list(METHODS),
    )
    subtrain_means = get_user_means(R_subtrain)

    diagnostics_rows = []
    baseline_rows = []
    validation_rows = []
    replacement_rows = []
    neighbor_rows = []
    example_frames = []
    selected_validation_predictions = {}

    # -----------------------------------------------------
    # Part A: validation baselines, beta grid, and selection
    # -----------------------------------------------------

    for method in METHODS:
        print("\n" + "-" * 72)
        print(f"VALIDATION: {method}")
        print("-" * 72)

        result = similarity_results[method]
        reason_counts = result.reason_counts()

        diagnostics_rows.append({
            "method": method,
            "attempted_comparisons": result.n_pairs_attempted,
            "comparisons_with_overlap": result.n_pairs_with_overlap,
            "positive_similarities": int(
                np.sum(np.isfinite(result.sim) & (result.sim > 0))
            ),
            "negative_similarities": int(
                np.sum(np.isfinite(result.sim) & (result.sim < 0))
            ),
            "undefined_similarities": int(np.sum(~np.isfinite(result.sim))),
            **{f"reason_{key}": value for key, value in reason_counts.items()},
        })

        baseline_neighborhoods = build_neighborhoods(result, k=K)
        baseline_frame = predict_pairs(
            R=R_subtrain,
            means=subtrain_means,
            test_u=val_u,
            test_i=val_i,
            test_r=val_r,
            neighborhoods=baseline_neighborhoods,
        )
        baseline_pred = prediction_array(baseline_frame)
        baseline_metric = compute_metrics(val_r, baseline_pred)

        baseline_rows.append({
            "method": method,
            "beta": "no_discount",
            **baseline_metric,
        })
        baseline_frame.assign(method=method, beta="no_discount").to_csv(
            OUTPUT_DIR / f"validation_predictions_{method}_no_discount.csv",
            index=False,
        )

        predictions_by_beta = {}

        for beta in BETAS:
            print(f"  beta={beta}: ", end="", flush=True)

            discounted_neighborhoods = build_neighborhoods(
                result, k=K, beta=beta
            )
            validate_neighborhood_indices(
                discounted_neighborhoods, R_subtrain.shape[0]
            )

            prediction_frame = predict_pairs(
                R=R_subtrain,
                means=subtrain_means,
                test_u=val_u,
                test_i=val_i,
                test_r=val_r,
                neighborhoods=discounted_neighborhoods,
            )
            predicted = prediction_array(prediction_frame)
            predictions_by_beta[beta] = predicted

            metrics = compute_metrics(val_r, predicted)
            validation_rows.append({
                "method": method,
                "beta": int(beta),
                **metrics,
            })

            prediction_frame.assign(
                method=method, beta=int(beta)
            ).to_csv(
                OUTPUT_DIR / f"validation_predictions_{method}_beta_{beta}.csv",
                index=False,
            )

            replacement_rows.extend(
                neighborhood_comparison(
                    baseline_neighborhoods,
                    discounted_neighborhoods,
                    target_users,
                    method,
                    beta,
                )
            )
            neighbor_rows.extend(
                neighbor_details(
                    discounted_neighborhoods,
                    method,
                    beta,
                    split.user_ids,
                )
            )

            print(
                f"MAE={metrics['mae']:.4f}, "
                f"RMSE={metrics['rmse']:.4f}, "
                f"coverage={metrics['coverage_pct']:.2f}%"
            )

        method_validation = pd.DataFrame([
            row for row in validation_rows if row["method"] == method
        ])
        eligible = method_validation[
            method_validation["n_predicted"] > 0
        ].copy()

        if eligible.empty:
            raise RuntimeError(
                f"No beta produced validation predictions for {method}."
            )

        eligible = eligible.sort_values(
            ["mae", "rmse", "coverage_pct"],
            ascending=[True, True, False],
        )
        best_beta = int(eligible.iloc[0]["beta"])
        selected_validation_predictions[method] = predictions_by_beta[best_beta]

        print(
            f"  selected beta for {method}: {best_beta} "
            "(lowest validation MAE; tie-break RMSE then coverage)"
        )

        example_frames.append(
            improved_worsened_examples(
                val_r,
                baseline_pred,
                predictions_by_beta[best_beta],
                val_u,
                val_i,
                method,
                best_beta,
            )
        )

    # Save consolidated validation artifacts.
    diagnostics_df = pd.DataFrame(diagnostics_rows)
    baseline_df = pd.DataFrame(baseline_rows)
    validation_df = pd.DataFrame(validation_rows)
    replacement_df = pd.DataFrame(replacement_rows)
    neighbor_df = pd.DataFrame(neighbor_rows)

    save_csv(diagnostics_df, "similarity_diagnostics_all_methods.csv")
    save_csv(baseline_df, "validation_baseline_metrics.csv")
    save_csv(validation_df, "validation_metrics_all_methods_by_beta.csv")
    save_csv(replacement_df, "neighbor_replacement_by_user_all_methods.csv")
    save_csv(neighbor_df, "discounted_top10_neighbors_all_methods.csv")

    replacement_summary = (
        replacement_df.groupby(["method", "beta"], as_index=False)
        .agg(
            mean_overlap=("overlap_count", "mean"),
            mean_replaced=("replaced_neighbors", "mean"),
            mean_replacement_pct=("replacement_pct", "mean"),
            users_with_changes=(
                "replaced_neighbors", lambda values: int((values > 0).sum())
            ),
        )
    )
    save_csv(replacement_summary, "neighbor_replacement_summary_all_methods.csv")

    examples_df = pd.concat(example_frames, ignore_index=True) if example_frames else pd.DataFrame()
    save_csv(examples_df, "improved_worsened_validation_examples_all_methods.csv")

    # Independent beta selection for each similarity method.
    selected_rows = []
    for method in METHODS:
        method_rows = validation_df[
            (validation_df["method"] == method)
            & (validation_df["n_predicted"] > 0)
        ].sort_values(
            ["mae", "rmse", "coverage_pct"],
            ascending=[True, True, False],
        )
        best = method_rows.iloc[0]
        selected_rows.append({
            "method": method,
            "selected_beta": int(best["beta"]),
            "k": int(K),
            "selection_partition": "validation",
            "selection_metric": "MAE",
            "validation_mae": float(best["mae"]),
            "validation_rmse": float(best["rmse"]),
            "validation_coverage_pct": float(best["coverage_pct"]),
        })

    selected_df = pd.DataFrame(selected_rows)
    save_csv(selected_df, "selected_beta_by_method.csv")

    # -----------------------------------------------------
    # Part B: refit on TRAIN and evaluate TEST once per method
    # -----------------------------------------------------

    print("\n" + "=" * 72)
    print("FINAL TEST EVALUATION")
    print("=" * 72)

    R_train = split.matrix("train")
    test_u, test_i, test_r = target_pairs(split, "test", target_users)

    if len(test_r) == 0:
        raise RuntimeError("No target-user test pairs were found.")

    print(f"Full training matrix: {R_train.shape}")
    print(f"Target-user test pairs: {len(test_r):,}")

    final_engine = UserSimilarityEngine(R_train)
    final_results = final_engine.compute(
        R_targets=R_train[target_users],
        target_ids=target_users,
        methods=list(METHODS),
    )
    final_means = get_user_means(R_train)

    test_metric_rows = []
    test_prediction_frames = []

    for row in selected_rows:
        method = row["method"]
        beta = int(row["selected_beta"])

        final_neighborhoods = build_neighborhoods(
            final_results[method],
            k=K,
            beta=beta,
        )
        validate_neighborhood_indices(
            final_neighborhoods, R_train.shape[0]
        )

        prediction_frame = predict_pairs(
            R=R_train,
            means=final_means,
            test_u=test_u,
            test_i=test_i,
            test_r=test_r,
            neighborhoods=final_neighborhoods,
        )
        predicted = prediction_array(prediction_frame)
        metrics = compute_metrics(test_r, predicted)

        test_metric_rows.append({
            "method": method,
            "selected_beta": beta,
            "k": int(K),
            **metrics,
        })

        prediction_frame = prediction_frame.assign(
            method=method, selected_beta=beta
        )
        prediction_frame.to_csv(
            OUTPUT_DIR / f"selected_beta_test_predictions_{method}.csv",
            index=False,
        )
        test_prediction_frames.append(prediction_frame)

        print(
            f"{method} (beta={beta}): "
            f"MAE={metrics['mae']:.4f}, "
            f"RMSE={metrics['rmse']:.4f}, "
            f"coverage={metrics['coverage_pct']:.2f}%"
        )

    test_metrics_df = pd.DataFrame(test_metric_rows)
    save_csv(test_metrics_df, "selected_beta_test_metrics_all_methods.csv")

    # A single long-format file makes the same test observations easy to compare.
    all_test_predictions = pd.concat(test_prediction_frames, ignore_index=True)
    save_csv(all_test_predictions, "selected_beta_test_predictions_all_methods.csv")

    print("\n" + "=" * 72)
    print("CS2 ALL-METHODS EXPERIMENT COMPLETED")
    print("=" * 72)
    print("\nSelected beta by method:")
    print(selected_df.to_string(index=False))
    print("\nFinal test metrics:")
    print(test_metrics_df.to_string(index=False))
    print(f"\nResults saved to: {OUTPUT_DIR.resolve()}")
    print("The original CS2 outputs and shared best-config file were not modified.")


if __name__ == "__main__":
    main()
