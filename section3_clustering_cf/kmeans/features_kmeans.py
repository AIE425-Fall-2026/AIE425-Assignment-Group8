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
Assigned Section: Section 3 – Part 1: Clustering Quality Versus Recommendation Quality

Run from project root:
    py -m section3_clustering_cf.kmeans.features_kmeans

Features are calculated from the fixed TRAIN partition only:
mean rating, log(1 + rating count), and rating standard deviation.
"""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from utils import config as C
from utils.data_loader import get_split, user_stats

SEED = int(C.SEED)
K_VALUES = tuple(int(k) for k in C.KMEANS_K_VALUES)
SILHOUETTE_SAMPLE_SIZE = 5000
OUTPUT_DIR = Path(C.OUT_S3_KMEANS)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def build_user_features(split):
    """Build the assignment's three features using TRAIN observations only."""
    stats = user_stats(split.matrix("train"))
    counts = np.asarray(stats["count"], dtype=np.int64)
    means = np.asarray(stats["mean"], dtype=float)
    stds = np.asarray(stats["std"], dtype=float)

    df = pd.DataFrame({
        "user_idx": np.arange(split.n_users, dtype=np.int64),
        "user_id": split.user_ids.astype(np.int64),
        "mean_rating": means,
        "log1p_rating_count": np.log1p(counts.astype(float)),
        "rating_std": stds,
        "rating_count": counts,
    })
    cols = ["mean_rating", "log1p_rating_count", "rating_std"]
    if df[cols].isna().any().any() or not np.isfinite(df[cols].to_numpy()).all():
        raise ValueError("Undefined training-only user features found; inspect the split.")
    return df


def standardize_features(features):
    cols = ["mean_rating", "log1p_rating_count", "rating_std"]
    scaler = StandardScaler()
    X = scaler.fit_transform(features[cols].to_numpy(dtype=float))
    if not np.isfinite(X).all():
        raise ValueError("Z-score standardized features contain non-finite values.")
    out = pd.DataFrame(X, columns=[f"z_{c}" for c in cols])
    out.insert(0, "user_id", features["user_id"].to_numpy())
    out.insert(0, "user_idx", features["user_idx"].to_numpy())
    return X, out, scaler


def estimate_elbow_k(metrics):
    """Maximum perpendicular distance from the endpoint WCSS line."""
    x = metrics["k"].to_numpy(dtype=float)
    y = metrics["wcss"].to_numpy(dtype=float)
    xn = (x - x.min()) / (x.max() - x.min())
    yrange = y.max() - y.min()
    yn = (y - y.min()) / yrange if yrange else np.zeros_like(y)
    x1, y1, x2, y2 = xn[0], yn[0], xn[-1], yn[-1]
    den = np.hypot(y2 - y1, x2 - x1)
    d = (np.abs((y2-y1)*xn - (x2-x1)*yn + x2*y1 - y2*x1) / den
         if den else np.zeros_like(xn))
    d[[0, -1]] = -np.inf
    return int(x[np.argmax(d)])


def fit_and_evaluate(X, features):
    """Fit K-means and save WCSS, sampled silhouette, assignments and profiles."""
    if len(set(K_VALUES)) != len(K_VALUES):
        raise ValueError(f"Duplicate K values: {K_VALUES}")
    if any(k < 2 or k >= len(X) for k in K_VALUES):
        raise ValueError(f"Invalid K values for {len(X)} users: {K_VALUES}")

    metrics, profile_frames = [], []
    assignments = features[["user_idx", "user_id"]].copy()
    n_sample = min(SILHOUETTE_SAMPLE_SIZE, len(X))

    for k in K_VALUES:
        print(f"\nFitting K-means K={k} ...")
        t0 = time.perf_counter()
        model = KMeans(
            n_clusters=k, random_state=SEED, n_init=10,
            max_iter=300, algorithm="lloyd"
        )
        labels = model.fit_predict(X)
        fit_seconds = time.perf_counter() - t0

        # The assignment permits a representative silhouette sample when
        # full-data silhouette computation is impractical (PDF page 12).
        sil = silhouette_score(
            X, labels, sample_size=n_sample,
            random_state=SEED, metric="euclidean"
        )
        metrics.append({
            "k": int(k), "wcss": float(model.inertia_),
            "silhouette": float(sil), "fit_seconds": float(fit_seconds),
            "silhouette_sample_size": int(n_sample),
            "n_users": int(len(X)), "n_iter": int(model.n_iter_)
        })
        assignments[f"cluster_k{k}"] = labels.astype(np.int32)

        p = features.copy()
        p["cluster"] = labels
        profile = p.groupby("cluster", as_index=False).agg(
            users=("user_id", "size"),
            mean_rating=("mean_rating", "mean"),
            median_mean_rating=("mean_rating", "median"),
            mean_rating_count=("rating_count", "mean"),
            median_rating_count=("rating_count", "median"),
            mean_rating_std=("rating_std", "mean"),
            median_rating_std=("rating_std", "median")
        )
        profile.insert(0, "k", int(k))
        profile["user_share_pct"] = 100.0 * profile["users"] / len(features)
        profile_frames.append(profile)

        sizes = np.bincount(labels, minlength=k)
        print(
            f"WCSS={model.inertia_:.3f} | silhouette={sil:.4f} | "
            f"cluster sizes={sizes.min()}..{sizes.max()} | "
            f"fit={fit_seconds:.2f}s"
        )

    return (
        pd.DataFrame(metrics).sort_values("k").reset_index(drop=True),
        assignments,
        pd.concat(profile_frames, ignore_index=True)
    )


def save_plots(metrics):
    elbow = OUTPUT_DIR / "kmeans_elbow_curve.png"
    silhouette = OUTPUT_DIR / "kmeans_silhouette_curve.png"

    plt.figure(figsize=(8, 5))
    plt.plot(metrics["k"], metrics["wcss"], marker="o")
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Within-cluster sum of squares (WCSS)")
    plt.title("K-means Elbow Curve")
    plt.xticks(metrics["k"])
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(elbow, dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(metrics["k"], metrics["silhouette"], marker="o")
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Silhouette score")
    plt.title("K-means Silhouette Score")
    plt.xticks(metrics["k"])
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(silhouette, dpi=200)
    plt.close()
    return elbow, silhouette


def main():
    t0 = time.perf_counter()
    print("=" * 68)
    print("SECTION 3 PART 1 - K-MEANS CLUSTERING QUALITY")
    print("=" * 68)
    print(f"K values: {K_VALUES} | seed: {SEED}")

    split = get_split(force=False)
    print(
        f"Fixed split loaded: {split.n_users:,} users, "
        f"{len(split.idx['train']):,} train ratings."
    )
    print("Feature construction uses TRAIN only; validation/test are not used.")

    features = build_user_features(split)
    X, scaled, scaler = standardize_features(features)
    feature_file = OUTPUT_DIR / "user_features_train_only.csv"
    scaled_file = OUTPUT_DIR / "user_features_zscore.csv"
    features.to_csv(feature_file, index=False)
    scaled.to_csv(scaled_file, index=False)

    metrics, assignments, profiles = fit_and_evaluate(X, features)
    elbow_k = estimate_elbow_k(metrics)

    # Use the elbow K and its immediate tested neighbors as the local
    # elbow region; within that region, select the highest silhouette.
    ks = metrics["k"].to_numpy(dtype=int)
    pos = int(np.where(ks == elbow_k)[0][0])
    candidates = [int(ks[j]) for j in range(max(0, pos-1), min(len(ks), pos+2))]
    recommended = int(
        metrics[metrics["k"].isin(candidates)]
        .sort_values(["silhouette", "k"], ascending=[False, True])
        .iloc[0]["k"]
    )

    assignments_file = OUTPUT_DIR / "cluster_assignments_all_k.csv"
    metrics_file = OUTPUT_DIR / "kmeans_quality_metrics.csv"
    profiles_file = OUTPUT_DIR / "cluster_characterization_all_k.csv"
    assignments.to_csv(assignments_file, index=False)
    metrics.to_csv(metrics_file, index=False)
    profiles.to_csv(profiles_file, index=False)
    elbow_plot, silhouette_plot = save_plots(metrics)

    summary = {
        "experiment": "Section 3 Part 1 - K-means clustering quality",
        "feature_source": "fixed training partition only",
        "features": ["mean_rating", "log1p_rating_count", "rating_std"],
        "standardization": "Z-score via StandardScaler",
        "seed": SEED,
        "k_values": list(K_VALUES),
        "n_users": int(split.n_users),
        "n_training_ratings": int(len(split.idx["train"])),
        "silhouette_sample_size": int(min(SILHOUETTE_SAMPLE_SIZE, split.n_users)),
        "silhouette_random_state": SEED,
        "elbow_k_estimate": elbow_k,
        "silhouette_candidate_ks_near_elbow": candidates,
        "recommended_k_for_followup_cf": recommended,
        "recommendation_rule": (
            "Estimate elbow using maximum normalized perpendicular distance "
            "from endpoint WCSS line; among elbow K and its immediate tested "
            "neighbors, choose the highest silhouette score."
        ),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "outputs": [
            feature_file.name, scaled_file.name, assignments_file.name,
            metrics_file.name, profiles_file.name, elbow_plot.name,
            silhouette_plot.name
        ],
        "elapsed_seconds": time.perf_counter() - t0
    }
    summary_file = OUTPUT_DIR / "kmeans_experiment_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nK-MEANS QUALITY RESULTS")
    print(metrics[["k", "wcss", "silhouette", "fit_seconds"]].to_string(index=False))
    print(f"\nEstimated elbow K: {elbow_k}")
    print(f"Silhouette candidates near elbow: {candidates}")
    print(f"Recommended K for follow-up CF: {recommended}")
    print(f"\nAll outputs saved in: {OUTPUT_DIR.resolve()}")
    print(f"Elapsed: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
