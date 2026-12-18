# Course: AIE425 - Intelligent Recommender Systems (Fall 2026-2027)
# Assignment: Neighborhood-Based Collaborative Filtering and Clustering-Based CF
# Group: 8
# Group Members:
# 1. Mostafa Karam Yehia - 222101620
# 2. Mohamed Mahmoud Ghalwash - 222101431
# 3. Amr Wael Abdelrazek Abdelaal Mohamed - 222101121

"""AIE425 Section 3 Part 3: theoretical and measured complexity analysis.

Consumes existing experiment outputs; it does not rerun or overwrite model
experiments. Computes required pair-count formulas, 64-bit dense-matrix memory
estimates, cluster imbalance, K-sensitivity summaries, and offline/online cost.

Run from project root:
    py -m section3_clustering_cf.complexity.complexity_analysis
"""
from __future__ import annotations
import json
import ast
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = RESULTS / "section3_complexity_analysis"
BYTES_PER_FLOAT64 = 8


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def bytes_label(n):
    n = float(n)
    return {"bytes": int(round(n)), "MiB": n / (1024 ** 2), "GiB": n / (1024 ** 3)}


def theoretical_counts_from_sizes(cluster_sizes):
    sizes = np.asarray(cluster_sizes, dtype=np.int64)
    sizes = sizes[sizes > 0]
    m = int(sizes.sum())
    global_count = m * (m - 1) // 2
    cluster_count = int(np.sum(sizes * (sizes - 1) // 2))
    global_mem = m * m * BYTES_PER_FLOAT64
    strict_mem = int(np.sum(sizes.astype(object) ** 2)) * BYTES_PER_FLOAT64
    return {
        "n_users": m,
        "n_clusters": int(len(sizes)),
        "cluster_sizes": sizes.tolist(),
        "min_cluster_size": int(sizes.min()),
        "max_cluster_size": int(sizes.max()),
        "mean_cluster_size": float(sizes.mean()),
        "cluster_size_cv": float(sizes.std(ddof=0) / sizes.mean()),
        "global_pairwise_comparisons": int(global_count),
        "strict_cluster_pairwise_comparisons": cluster_count,
        "pairwise_reduction_pct": float((1 - cluster_count / global_count) * 100),
        "comparison_reduction_factor": float(global_count / cluster_count) if cluster_count else None,
        "global_dense_similarity_memory": bytes_label(global_mem),
        "strict_dense_similarity_memory": bytes_label(strict_mem),
        "dense_memory_reduction_pct": float((1 - strict_mem / global_mem) * 100),
    }


def theoretical_counts(labels):
    sizes = pd.Series(labels).value_counts().to_numpy(dtype=np.int64)
    return theoretical_counts_from_sizes(sizes)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assignments_path = RESULTS / "section3_kmeans" / "cluster_assignments_all_k.csv"
    k_metrics_path = RESULTS / "section3_k_sensitivity" / "k_sensitivity_validation_metrics.csv"
    if not assignments_path.exists() or not k_metrics_path.exists():
        raise FileNotFoundError("Missing K-means assignments or K-sensitivity outputs; run the existing Section 3 experiments first.")

    assignments = pd.read_csv(assignments_path)
    k_metrics = pd.read_csv(k_metrics_path)
    k_rows = []
    if "cluster_sizes_subtrain" not in k_metrics.columns:
        raise RuntimeError(
            "K-sensitivity results predate the complexity audit patch. "
            "Rerun section3_clustering_cf.kmeans.k_sensitivity_analysis first "
            "so every K exports its SUBTRAIN cluster sizes."
        )
    for k in (5, 10, 15, 20, 30, 50):
        measured = k_metrics.loc[k_metrics.k == k]
        if measured.empty:
            continue
        m = measured.iloc[0].to_dict()
        sizes = ast.literal_eval(m["cluster_sizes_subtrain"]) if isinstance(m["cluster_sizes_subtrain"], str) else m["cluster_sizes_subtrain"]
        theory = theoretical_counts_from_sizes(sizes)
        k_rows.append({
            "k": k,
            **{key: theory[key] for key in ["n_users", "n_clusters", "min_cluster_size", "max_cluster_size", "mean_cluster_size", "cluster_size_cv", "global_pairwise_comparisons", "strict_cluster_pairwise_comparisons", "pairwise_reduction_pct", "comparison_reduction_factor"]},
            "global_dense_memory_MiB": theory["global_dense_similarity_memory"]["MiB"],
            "strict_dense_memory_MiB": theory["strict_dense_similarity_memory"]["MiB"],
            "dense_memory_reduction_pct": theory["dense_memory_reduction_pct"],
            "validation_mae": m.get("mae"), "validation_rmse": m.get("rmse"),
            "validation_coverage_pct": m.get("coverage_pct"),
            "measured_similarity_comparisons_for_30_targets": m.get("similarity_pairwise_comparisons"),
            "measured_similarity_seconds": m.get("similarity_total_seconds"),
            "measured_neighborhood_seconds": m.get("neighborhood_build_seconds"),
            "measured_prediction_seconds": m.get("prediction_seconds"),
            "kmeans_fit_seconds_offline": m.get("kmeans_fit_seconds"),
            "silhouette_seconds_offline": m.get("silhouette_seconds"),
            "total_experiment_seconds": m.get("total_experiment_seconds"),
        })
    k_df = pd.DataFrame(k_rows)
    k_df.to_csv(OUT / "k_sensitivity_complexity.csv", index=False)

    # Part 3 global / strict / boundary-relaxed comparison at the selected K.
    boundary = read_json(RESULTS / "section3_boundary_relaxation" / "test_experiment_summary.json")
    labels = assignments["cluster_k15"].to_numpy()
    theory15 = theoretical_counts(labels)
    methods = {row["method"]: row for row in boundary["methods"]}
    strict_detail = pd.read_csv(RESULTS / "section3_boundary_relaxation" / "test_cluster_computation_details.csv")
    relaxed_q = int(boundary["selected_configuration"]["q"])
    relaxed_blocks = strict_detail[(strict_detail.q == relaxed_q) & (strict_detail.method == "boundary_relaxed_cf")]
    relaxed_candidate_users = relaxed_blocks.candidate_users.to_numpy(dtype=np.int64)
    relaxed_target_users = relaxed_blocks.target_users.to_numpy(dtype=np.int64)
    # The implementation computes dense target-row x candidate-column blocks.
    relaxed_dense_bytes = int(np.sum(relaxed_candidate_users.astype(object) * relaxed_target_users.astype(object))) * BYTES_PER_FLOAT64

    rows = []
    for name in ("global_cf", "strict_cf", "boundary_relaxed_cf"):
        r = methods[name]
        if name == "global_cf":
            pair_count = theory15["global_pairwise_comparisons"]
            mem = theory15["global_dense_similarity_memory"]["bytes"]
            mem_scope = "theoretical full dense user-user matrix"
        elif name == "strict_cf":
            pair_count = theory15["strict_cluster_pairwise_comparisons"]
            mem = theory15["strict_dense_similarity_memory"]["bytes"]
            mem_scope = "theoretical sum of dense within-cluster matrices"
        else:
            pair_count = int(r["similarity_pairwise_comparisons"])
            mem = relaxed_dense_bytes
            mem_scope = "upper-bound dense candidate blocks for target clusters"
        rows.append({
            "configuration": name,
            "n_requested": r["n_requested"], "n_predicted": r["n_predicted"],
            "coverage_pct": r["coverage_pct"], "mae": r["mae"], "rmse": r["rmse"],
            "pairwise_comparisons_measured": r["similarity_pairwise_comparisons"],
            "pairwise_comparisons_theoretical_all_users": pair_count,
            "similarity_engine_build_seconds": r["similarity_engine_build_seconds"],
            "similarity_computation_seconds": r["similarity_computation_seconds"],
            "similarity_total_seconds": r["similarity_total_seconds"],
            "neighborhood_build_seconds": r["neighborhood_build_seconds"],
            "prediction_seconds_online": r["prediction_seconds"],
            "offline_kmeans_feature_seconds": boundary.get("kmeans_feature_seconds", 0),
            "offline_kmeans_fit_seconds": boundary.get("kmeans_fit_seconds", 0),
            "estimated_dense_similarity_memory_bytes": mem,
            "estimated_dense_similarity_memory_MiB": mem / (1024 ** 2),
            "memory_estimate_scope": mem_scope,
        })
    pd.DataFrame(rows).to_csv(OUT / "global_strict_relaxed_complexity.csv", index=False)

    summary = {
        "experiment": "Section 3 Part 3 - Computational Complexity Challenge",
        "selected_k": 15,
        "theoretical_k15": theory15,
        "boundary_relaxation_q": relaxed_q,
        "boundary_relaxation_L": int(boundary["selected_configuration"]["L"]),
        "offline_online_definitions": {
            "offline": "feature extraction, scaling, K-means fitting, and (if used) similarity preprocessing/cache construction before serving requests",
            "online": "target-to-candidate similarity lookup/computation not precomputed, neighborhood construction, and rating prediction for requested pairs",
            "timing_caveat": "The supplied experiment timers measure engine construction, similarity computation, neighborhood construction, and prediction separately; do not add K-means times to online latency.",
        },
        "memory_method": "Estimated dense similarity storage as number_of_entries * 8 bytes (float64); this is a theoretical storage comparison, not measured process peak RAM.",
        "cluster_imbalance": {"min": theory15["min_cluster_size"], "max": theory15["max_cluster_size"],
                              "mean": theory15["mean_cluster_size"], "coefficient_of_variation": theory15["cluster_size_cv"]},
        "limitations": ["Theoretical all-user comparison counts are not the same as measured comparisons for the 30-target-user cohort.",
                        "Dense-matrix memory estimates are not measured peak resident memory.",
                        "Boundary-relaxed memory estimates the dense target-user-by-candidate-user blocks actually shaped by the saved experiment; sparse preprocessing structures are excluded.",
                        "Runtime is hardware- and load-dependent."],
    }
    with open(OUT / "complexity_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    global_row = methods["global_cf"]
    strict_row = methods["strict_cf"]
    relaxed_row = methods["boundary_relaxed_cf"]
    markdown = f"""# Section 3 Part 3 — Computational Complexity Challenge

## Theoretical comparison counts

For m={theory15['n_users']:,} active users and K=15 clusters:

- Global comparisons: C_global = m(m-1)/2 = **{theory15['global_pairwise_comparisons']:,}**.
- Strict within-cluster comparisons: C_cluster = sum(m_c(m_c-1)/2) = **{theory15['strict_cluster_pairwise_comparisons']:,}**.
- Theoretical pair-count reduction: **{theory15['pairwise_reduction_pct']:.2f}%** (factor {theory15['comparison_reduction_factor']:.2f}x).

## Dense float64 memory estimates

- Global dense matrix: **{theory15['global_dense_similarity_memory']['GiB']:.2f} GiB**.
- Sum of strict within-cluster dense matrices: **{theory15['strict_dense_similarity_memory']['GiB']:.2f} GiB**.
- Estimated dense-storage reduction: **{theory15['dense_memory_reduction_pct']:.2f}%**.

These are theoretical storage estimates (8 bytes per float64 entry), not measured peak RAM.

## Measured TEST comparison at K=15

| Configuration | MAE | RMSE | Coverage | Measured comparisons | Similarity time (s) | Prediction time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Global | {global_row['mae']:.4f} | {global_row['rmse']:.4f} | {global_row['coverage_pct']:.2f}% | {global_row['similarity_pairwise_comparisons']:,} | {global_row['similarity_total_seconds']:.4f} | {global_row['prediction_seconds']:.4f} |
| Strict | {strict_row['mae']:.4f} | {strict_row['rmse']:.4f} | {strict_row['coverage_pct']:.2f}% | {strict_row['similarity_pairwise_comparisons']:,} | {strict_row['similarity_total_seconds']:.4f} | {strict_row['prediction_seconds']:.4f} |
| Boundary-relaxed | {relaxed_row['mae']:.4f} | {relaxed_row['rmse']:.4f} | {relaxed_row['coverage_pct']:.2f}% | {relaxed_row['similarity_pairwise_comparisons']:,} | {relaxed_row['similarity_total_seconds']:.4f} | {relaxed_row['prediction_seconds']:.4f} |

The measured cohort comparison counts are not the same quantity as the theoretical all-user pair counts.

## Q3.9–Q3.12

**Q3.9 Why might a 90% reduction in similarity comparisons produce a much smaller reduction in total execution time?**

Similarity comparisons are only one component of total runtime. Data loading, sparse-matrix construction, similarity-engine initialization, clustering, neighborhood construction, prediction, memory allocation, and Python overhead remain. Amdahl's law limits the overall speedup when unaffected stages dominate.

**Q3.10 Can increasing K reduce computational cost while increasing prediction error?**

Yes. More clusters generally reduce the candidate pool and pairwise comparisons, but stricter partitions exclude more cross-cluster neighbors. The K-sensitivity validation table reports both cost and prediction metrics so this trade-off can be assessed rather than assuming that lower cost preserves accuracy or coverage.

**Q3.11 Why can two clustering configurations with the same K require substantially different numbers of similarity comparisons?**

The count depends on the cluster-size distribution, not K alone: C_cluster = sum(m_c(m_c-1)/2). Balanced clusters minimize this sum for fixed m and K; imbalanced clusters increase it. The cluster-size coefficient of variation and min/max sizes are reported in `complexity_summary.json`.

**Q3.12 Under what conditions might clustering introduce more overhead than the computational savings it provides?**

Clustering can be counterproductive when the dataset or candidate pool is small, K-means feature extraction and fitting are expensive, clusters are highly imbalanced, users change frequently and force repeated refitting, or cross-cluster search and boundary relaxation restore much of the excluded candidate set. Offline clustering cost must be amortized over enough online requests.

## Offline versus online cost

Feature extraction, scaling and K-means fitting are offline preprocessing. Similarity computation (if not cached), neighborhood construction and rating prediction are online request costs. The experiment times these stages separately; runtime is hardware-dependent.

## Limitations

{chr(10).join('- ' + x for x in summary['limitations'])}

"""
    (OUT / "Q3_9_to_Q3_12_answers.md").write_text(markdown, encoding="utf-8")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
