# Course: AIE425 - Intelligent Recommender Systems (Fall 2026-2027)
# Assignment: Neighborhood-Based Collaborative Filtering and Clustering-Based CF
# Group: 8
# Group Members:
# 1. Mostafa Karam Yehia - 222101620
# 2. Mohamed Mahmoud Ghalwash - 222101431
# 3. Amr Wael Abdelrazek Abdelaal Mohamed - 222101121


"""
AIE425 - Intelligent Recommender Systems
Section 1 - Part 1: Rating Distribution and User Behavior

Descriptive analysis on the complete cleaned MovieLens 10M dataset.

The existing fixed train/test split is not modified.
Missing ratings remain structurally absent, never represented as zero.
"""

import json
import logging
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import pearsonr, spearmanr

from utils import config as C
from utils.data_loader import (
    load_raw_ratings,
    clean_ratings,
    build_csr,
    user_stats,
    item_stats,
)


# =========================================================
# 1. PATHS AND LOGGING
# =========================================================

OUTPUT_DIR = C.PROJECT_ROOT / "results" / "section1_statistical_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

log = logging.getLogger(__name__)

RATING_VALUES = np.arange(0.5, 5.01, 0.5)


# =========================================================
# 2. LOAD AND CLEAN THE COMPLETE DATASET
# =========================================================

def load_clean_dataset():

    log.info("Loading complete MovieLens ratings dataset...")

    raw_df = load_raw_ratings()

    log.info("Cleaning ratings using the shared project utility...")

    clean_df, cleaning_report = clean_ratings(raw_df)

    log.info("Raw ratings: %s", f"{len(raw_df):,}")
    log.info("Clean ratings: %s", f"{len(clean_df):,}")

    return clean_df, cleaning_report


# =========================================================
# 3. BUILD COMPLETE SPARSE USER-ITEM MATRIX
# =========================================================

def build_complete_matrix(clean_df):

    user_ids = np.sort(clean_df["user_id"].unique())
    item_ids = np.sort(clean_df["item_id"].unique())

    user_to_index = {
        user_id: index
        for index, user_id in enumerate(user_ids)
    }

    item_to_index = {
        item_id: index
        for index, item_id in enumerate(item_ids)
    }

    user_indices = (
        clean_df["user_id"]
        .map(user_to_index)
        .to_numpy()
    )

    item_indices = (
        clean_df["item_id"]
        .map(item_to_index)
        .to_numpy()
    )

    ratings = clean_df["rating"].to_numpy(dtype=np.float64)

    R = build_csr(
        user_indices,
        item_indices,
        ratings,
        len(user_ids),
        len(item_ids),
    )

    return R, user_ids, item_ids


# =========================================================
# 4. BASIC DATASET STATISTICS
# =========================================================

def calculate_basic_statistics(clean_df, R):

    n_users, n_items = R.shape
    n_ratings = int(R.nnz)

    possible_ratings = n_users * n_items

    density = n_ratings / possible_ratings
    sparsity = 1.0 - density

    statistics = {
        "number_of_users": int(n_users),
        "number_of_items": int(n_items),
        "number_of_observed_ratings": n_ratings,
        "possible_user_item_pairs": int(possible_ratings),

        "matrix_density": float(density),
        "matrix_density_percentage": float(density * 100),

        "matrix_sparsity": float(sparsity),
        "matrix_sparsity_percentage": float(sparsity * 100),

        "global_average_rating": float(clean_df["rating"].mean()),
        "minimum_rating": float(clean_df["rating"].min()),
        "maximum_rating": float(clean_df["rating"].max()),
    }

    return statistics


# =========================================================
# 5. USER AND ITEM STATISTICS
# =========================================================

def calculate_user_item_statistics(R, user_ids, item_ids):

    users = user_stats(R)
    items = item_stats(R)

    user_df = pd.DataFrame({
        "user_id": user_ids,
        "rating_count": users["count"],
        "average_rating": users["mean"],
        "rating_std": users["std"],
    })

    item_df = pd.DataFrame({
        "item_id": item_ids,
        "rating_count": items["count"],
        "average_rating": items["mean"],
    })

    return user_df, item_df


# =========================================================
# 6. RATING FREQUENCY DISTRIBUTION AND PLOT
# =========================================================

def analyze_rating_distribution(clean_df):

    distribution = (
        clean_df["rating"]
        .value_counts()
        .sort_index()
        .rename_axis("rating")
        .reset_index(name="frequency")
    )

    distribution["percentage"] = (
        distribution["frequency"]
        / len(clean_df)
        * 100
    )

    distribution.to_csv(
        OUTPUT_DIR / "rating_distribution.csv",
        index=False,
    )

    plt.figure(figsize=(10, 6))

    plt.bar(
        distribution["rating"],
        distribution["frequency"],
    )

    plt.title("MovieLens Rating Frequency Distribution")
    plt.xlabel("Rating")
    plt.ylabel("Number of Ratings")

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "rating_frequency_distribution.png",
        dpi=300,
    )

    plt.close()

    return distribution


# =========================================================
# 7. TOP 10% MOST FREQUENTLY RATED ITEMS
# =========================================================

def analyze_top_items(item_df):

    n_items = len(item_df)

    top_n = math.ceil(0.10 * n_items)

    ranked_items = item_df.sort_values(
        ["rating_count", "item_id"],
        ascending=[False, True],
    ).copy()

    top_items = ranked_items.head(top_n).copy()

    total_ratings = int(item_df["rating_count"].sum())

    top_ratings = int(top_items["rating_count"].sum())

    share = top_ratings / total_ratings

    top_items.to_csv(
        OUTPUT_DIR / "top_10_percent_items.csv",
        index=False,
    )

    result = {
        "definition": (
            "Exactly ceil(10% of all items), ranked by rating count "
            "descending; ties are broken by item_id ascending."
        ),
        "total_items": int(n_items),
        "top_items_count": int(top_n),
        "total_observed_ratings": total_ratings,
        "ratings_received_by_top_items": top_ratings,
        "share_of_all_ratings": float(share),
        "share_of_all_ratings_percentage": float(share * 100),
    }

    with open(
        OUTPUT_DIR / "top_items_statistics.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(result, file, indent=4)

    return result


# =========================================================
# 8. CLASSIFY USERS: STRICT, MODERATE, GENEROUS
# =========================================================

def classify_users(user_df):

    user_df = user_df.copy()

    lower_threshold = user_df["average_rating"].quantile(1 / 3)
    upper_threshold = user_df["average_rating"].quantile(2 / 3)

    conditions = [
        user_df["average_rating"] <= lower_threshold,
        user_df["average_rating"] <= upper_threshold,
    ]

    categories = [
        "Strict",
        "Moderate",
    ]

    user_df["rater_category"] = np.select(
        conditions,
        categories,
        default="Generous",
    )

    user_df.to_csv(
        OUTPUT_DIR / "user_statistics_with_categories.csv",
        index=False,
    )

    thresholds = {
        "classification_method": "Tertile-based classification",
        "strict_rule": f"average_rating <= {lower_threshold}",
        "moderate_rule": (
            f"{lower_threshold} < average_rating <= {upper_threshold}"
        ),
        "generous_rule": f"average_rating > {upper_threshold}",
        "lower_threshold": float(lower_threshold),
        "upper_threshold": float(upper_threshold),
    }

    with open(
        OUTPUT_DIR / "rater_category_thresholds.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(thresholds, file, indent=4)

    return user_df, thresholds


# =========================================================
# 9. COMPARE USER ACTIVITY BY RATER CATEGORY
# =========================================================

def analyze_rater_categories(user_df):

    category_order = [
        "Strict",
        "Moderate",
        "Generous",
    ]

    summary = (
        user_df.groupby("rater_category")
        .agg(
            number_of_users=("user_id", "count"),
            average_rating=("average_rating", "mean"),
            average_rating_count=("rating_count", "mean"),
            median_rating_count=("rating_count", "median"),
            std_rating_count=("rating_count", "std"),
        )
        .reindex(category_order)
        .reset_index()
    )

    summary["percentage_of_users"] = (
        summary["number_of_users"]
        / len(user_df)
        * 100
    )

    summary.to_csv(
        OUTPUT_DIR / "rater_category_summary.csv",
        index=False,
    )

    return summary


# =========================================================
# 10. RELATIONSHIP BETWEEN RATING ACTIVITY AND AVERAGE RATING
# =========================================================

def analyze_activity_vs_average(user_df):

    x = user_df["rating_count"].to_numpy(dtype=np.float64)
    y = user_df["average_rating"].to_numpy(dtype=np.float64)

    pearson_result = pearsonr(x, y)
    spearman_result = spearmanr(x, y)

    results = {
        "number_of_users": int(len(user_df)),
        "pearson_correlation": float(pearson_result.statistic),
        "pearson_p_value": float(pearson_result.pvalue),
        "spearman_correlation": float(spearman_result.statistic),
        "spearman_p_value": float(spearman_result.pvalue),
        "interpretation_note": (
            "Correlation describes association, not causation."
        ),
    }

    with open(
        OUTPUT_DIR / "activity_vs_average_correlation.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(results, file, indent=4)

    plt.figure(figsize=(10, 6))

    plt.scatter(
        x,
        y,
        alpha=0.20,
        s=10,
    )

    plt.xscale("log")

    plt.title("User Rating Activity vs Average Rating")
    plt.xlabel("Number of Ratings per User (log scale)")
    plt.ylabel("User Average Rating")

    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "activity_vs_average_scatter.png",
        dpi=300,
    )

    plt.close()

    return results


# =========================================================
# 11. FIND THREE USERS WITH SIMILAR MEANS BUT DIFFERENT
#     RATING DISTRIBUTIONS
# =========================================================

def analyze_similar_means_different_histories(clean_df, user_df):

    log.info(
        "Searching for three users with similar average ratings "
        "but different rating distributions..."
    )

    # Require at least 20 ratings per user.
    eligible_users = user_df[
        user_df["rating_count"] >= 20
    ].copy()

    # Round average ratings to two decimal places.
    # Users in the same group have nearly identical averages.
    eligible_users["rounded_mean"] = (
        eligible_users["average_rating"].round(2)
    )

    # Build one rating-frequency profile per user.
    user_rating_counts = (
        clean_df.groupby(["user_id", "rating"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=RATING_VALUES, fill_value=0)
    )

    # Convert counts into proportions.
    user_rating_profiles = user_rating_counts.div(
        user_rating_counts.sum(axis=1),
        axis=0,
    )

    # Keep only users meeting the minimum activity requirement.
    user_rating_profiles = user_rating_profiles.loc[
        user_rating_profiles.index.isin(eligible_users["user_id"])
    ]

    best_selection = None
    best_score = -1.0

    # Examine groups with the same rounded average.
    grouped_users = eligible_users.groupby(
        "rounded_mean",
        sort=True,
    )

    for rounded_mean, group in grouped_users:

        if len(group) < 3:
            continue

        # Select users with low, middle, and high rating standard deviation.
        ordered = group.sort_values(
            ["rating_std", "user_id"],
            ascending=[True, True],
        )

        selected_indices = [
            0,
            len(ordered) // 2,
            len(ordered) - 1,
        ]

        selected = ordered.iloc[selected_indices].copy()

        selected_ids = selected["user_id"].tolist()

        profiles = user_rating_profiles.loc[selected_ids].to_numpy(
            dtype=np.float64
        )

        # Total Variation Distance:
        # TVD(P, Q) = 0.5 * sum(abs(P_i - Q_i))
        distance_01 = 0.5 * np.abs(profiles[0] - profiles[1]).sum()
        distance_02 = 0.5 * np.abs(profiles[0] - profiles[2]).sum()
        distance_12 = 0.5 * np.abs(profiles[1] - profiles[2]).sum()

        total_distance = (
            distance_01 + distance_02 + distance_12
        )

        # Choose the group with the greatest total pairwise distance.
        if total_distance > best_score:

            best_score = total_distance

            best_selection = {
                "rounded_mean": float(rounded_mean),
                "selected_users": selected.copy(),
                "distances": {
                    "user_1_vs_user_2": float(distance_01),
                    "user_1_vs_user_3": float(distance_02),
                    "user_2_vs_user_3": float(distance_12),
                    "sum_of_pairwise_distances": float(total_distance),
                },
            }

    if best_selection is None:
        raise ValueError(
            "Could not find a group of at least three eligible users "
            "with the same rounded average rating."
        )

    selected_users = best_selection["selected_users"].copy()

    selected_ids = selected_users["user_id"].tolist()

    # Create a readable table of selected user profiles.
    selected_profiles = user_rating_profiles.loc[selected_ids].copy()

    selected_profiles.index.name = "user_id"

    profile_output = selected_profiles.reset_index()

    profile_output.to_csv(
        OUTPUT_DIR / "three_users_rating_distributions.csv",
        index=False,
    )

    # Save selected user statistics.
    selected_output = selected_users[
        [
            "user_id",
            "rating_count",
            "average_rating",
            "rounded_mean",
            "rating_std",
        ]
    ].copy()

    selected_output.to_csv(
        OUTPUT_DIR / "three_users_similar_means.csv",
        index=False,
    )

    # Save pairwise TVD results.
    result = {
        "selection_criteria": {
            "minimum_ratings_per_user": 20,
            "average_rating_rounding": 2,
            "selection_method": (
                "For each rounded-mean group with at least three users, "
                "select users with the lowest, middle, and highest "
                "rating standard deviations. Choose the group with "
                "the greatest sum of pairwise Total Variation Distances."
            ),
        },
        "common_rounded_average": best_selection["rounded_mean"],
        "users": selected_output.to_dict(orient="records"),
        "pairwise_total_variation_distances": best_selection["distances"],
        "interpretation_note": (
            "Different rating distributions indicate different rating "
            "habits. They do not by themselves prove different item "
            "preferences because the users may have rated different items."
        ),
    }

    with open(
        OUTPUT_DIR / "three_users_comparison.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(result, file, indent=4)

    # Plot the three rating distributions.
    plt.figure(figsize=(10, 6))

    for user_id in selected_ids:

        profile = user_rating_profiles.loc[user_id]

        plt.plot(
            RATING_VALUES,
            profile.to_numpy(),
            marker="o",
            label=f"User {user_id}",
        )

    plt.title(
        "Rating Distributions of Three Users "
        "with Nearly Identical Average Ratings"
    )

    plt.xlabel("Rating")
    plt.ylabel("Proportion of User Ratings")

    plt.xticks(RATING_VALUES)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "three_users_rating_distributions.png",
        dpi=300,
    )

    plt.close()

    return result


# =========================================================
# 12. SAVE BASIC DATASET OUTPUTS
# =========================================================

def save_basic_outputs(
    cleaning_report,
    statistics,
    user_df,
    item_df,
):

    user_df.to_csv(
        OUTPUT_DIR / "user_statistics.csv",
        index=False,
    )

    item_df.to_csv(
        OUTPUT_DIR / "item_statistics.csv",
        index=False,
    )

    report = {
        "dataset_statistics": statistics,
        "cleaning_report": cleaning_report,
    }

    with open(
        OUTPUT_DIR / "dataset_statistics.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(report, file, indent=4)

    log.info("Basic output files saved to: %s", OUTPUT_DIR)


# =========================================================
# 13. DISPLAY RESULTS
# =========================================================

def print_basic_statistics(statistics):

    print("\n========== BASIC DATASET STATISTICS ==========")

    for key, value in statistics.items():

        if isinstance(value, float):
            print(f"{key:40}: {value:.6f}")
        else:
            print(f"{key:40}: {value:,}")


def print_distribution_and_top_items(distribution, top_result):

    print("\n========== RATING DISTRIBUTION ==========")

    print(distribution.to_string(index=False))

    print("\n========== TOP 10% MOST RATED ITEMS ==========")

    for key, value in top_result.items():

        if isinstance(value, float):
            print(f"{key:40}: {value:.6f}")
        else:
            print(f"{key:40}: {value}")


def print_category_results(thresholds, summary):

    print("\n========== RATER CATEGORY THRESHOLDS ==========")

    for key, value in thresholds.items():
        print(f"{key:40}: {value}")

    print("\n========== RATER CATEGORY SUMMARY ==========")

    print(summary.to_string(index=False))


def print_correlation_results(results):

    print("\n========== ACTIVITY VS AVERAGE RATING ==========")

    for key, value in results.items():

        if isinstance(value, float):
            print(f"{key:40}: {value:.8f}")
        else:
            print(f"{key:40}: {value}")


def print_three_users_results(result):

    print("\n========== THREE USERS WITH SIMILAR MEANS ==========")

    print(
        "Common rounded average:",
        result["common_rounded_average"],
    )

    users_df = pd.DataFrame(result["users"])

    print("\nSelected users:")
    print(users_df.to_string(index=False))

    print("\nPairwise Total Variation Distances:")

    for key, value in result[
        "pairwise_total_variation_distances"
    ].items():

        print(f"{key:40}: {value:.6f}")


# =========================================================
# 14. MAIN
# =========================================================

def main():

    # Load and clean complete dataset.
    clean_df, cleaning_report = load_clean_dataset()

    # Build complete sparse matrix.
    R, user_ids, item_ids = build_complete_matrix(clean_df)

    # Basic statistics.
    statistics = calculate_basic_statistics(clean_df, R)

    # User and item statistics.
    user_df, item_df = calculate_user_item_statistics(
        R,
        user_ids,
        item_ids,
    )

    # Rating distribution.
    distribution = analyze_rating_distribution(clean_df)

    # Top 10% most rated items.
    top_result = analyze_top_items(item_df)

    # Save basic outputs.
    save_basic_outputs(
        cleaning_report,
        statistics,
        user_df,
        item_df,
    )

    # Classify users.
    classified_users, thresholds = classify_users(user_df)

    # Compare activity across categories.
    category_summary = analyze_rater_categories(classified_users)

    # Correlation between rating activity and average rating.
    correlation_results = analyze_activity_vs_average(classified_users)

    # Find three users with similar means but different histories.
    three_users_result = analyze_similar_means_different_histories(
        clean_df,
        classified_users,
    )

    # Display results.
    print_basic_statistics(statistics)

    print_distribution_and_top_items(
        distribution,
        top_result,
    )

    print_category_results(
        thresholds,
        category_summary,
    )

    print_correlation_results(correlation_results)

    print_three_users_results(three_users_result)

    print("\n========== OUTPUT FILES ==========")

    output_files = [
        "user_statistics.csv",
        "item_statistics.csv",
        "rating_distribution.csv",
        "dataset_statistics.json",
        "rating_frequency_distribution.png",
        "top_10_percent_items.csv",
        "top_items_statistics.json",
        "user_statistics_with_categories.csv",
        "rater_category_thresholds.json",
        "rater_category_summary.csv",
        "activity_vs_average_correlation.json",
        "activity_vs_average_scatter.png",
        "three_users_similar_means.csv",
        "three_users_rating_distributions.csv",
        "three_users_comparison.json",
        "three_users_rating_distributions.png",
    ]

    for filename in output_files:
        print(filename)


if __name__ == "__main__":
    main()
