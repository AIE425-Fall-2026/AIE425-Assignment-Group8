# Course: AIE425 - Intelligent Recommender Systems (Fall 2026-2027)
# Assignment: Neighborhood-Based Collaborative Filtering and Clustering-Based CF
# Group: 8
# Group Members:
# 1. Mostafa Karam Yehia - 222101620
# 2. Mohamed Mahmoud Ghalwash - 222101431
# 3. Amr Wael Abdelrazek Abdelaal Mohamed - 222101121

"""
Course: AIE425 - Intelligent Recommender Systems (Fall 2026-2027)
Assignment: Neighborhood-Based Collaborative Filtering and Clustering-Based CF
Assigned Section: Section 3 - Part 2: The Missing Neighbor Problem (Tasks 1-7, Q3.5-Q3.8)

Neighbor preservation analysis (NP@10)

Run from the project root:
    py -m section3_clustering_cf.neighbor_preservation.np10_analysis
(or: py section3_clustering_cf/neighbor_preservation/np10_analysis.py)

What this script does
---------------------
T1  global top-10 neighbours of every selected target user
T2  cluster membership of every neighbour
T3  NP@10(u) = |N10_global(u) INTERSECT C(u)| / 10,  C(u) = users in u's cluster, excluding u
T4  average NP@10 over the 30 targets (and by activity group)
T5  the five users with the lowest NP@10
T6  global vs strict cluster-restricted predictions and errors for those five users
T7  is low NP@10 associated with larger prediction error? (all 30 targets, Spearman)
Q3.5-Q3.8  numerical evidence for the four analytical questions

Tasks 8-9 (boundary relaxation and the strict-vs-relaxed comparison) are ALREADY implemented in
section3_clustering_cf/missing_neighbor/boundary_relaxation.py. That script and its results are NOT
modified or repeated here. This script only READS results/section3_boundary_relaxation/ to give Q3.7
a reference and writes a compact reference table.

Shared setup (identical to Section 3 Part 1; nothing is changed)
----------------------------------------------------------------
* fixed split (seed 425), TRAINING matrix only for similarities, neighbours and predictions
* same 30 target users (results/target_users.csv) and the same target-user TEST pairs as
  cluster_vs_global_cf.py; test ratings are only used to evaluate, never to choose anything here
* mean-centered cosine, discount beta = 40, prediction neighbourhood size k = 40, positive
  similarities only; clusters = Stage-1 K-means assignment (K = 15, results/section3_kmeans/)
* NP@10 uses the TOP-10 neighbours (as the assignment defines it); the 40 neighbours that the
  predictions actually use are analysed as NP@40 (sensitivity check)
* No parameter is tuned in this script, so validation data is not needed here.

Verification built in
---------------------
The global and strict (cluster-restricted) predictions are re-derived here from one global similarity
matrix and compared with the group's saved results/section3_cluster_vs_global_cf/ predictions.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils import config as C                                                    # noqa: E402
from utils.data_loader import get_split                                           # noqa: E402
from utils.similarity import UserSimilarityEngine, Neighborhood, apply_discount, rank_positions  # noqa: E402
from utils.prediction import get_user_means, predict_pairs                        # noqa: E402
from utils.metrics import compute_metrics, per_user_metrics                       # noqa: E402

# ---------------------------------------------------------------------------
# Settings (identical to the group's Section 3 Part 1 experiment)
# ---------------------------------------------------------------------------
SIMILARITY_METHOD = C.SIM_MC_COSINE
BETA = 40
K_PREDICT = 40          # neighbourhood size used by the group's predictions
NP_K = 10               # assignment: top-10 neighbours
EXPECTED_CLUSTER_K = 15
N_LOWEST = 5
CHUNK_SIZE = 10
CROSSCHECK_ATOL = 1e-9

KMEANS_DIR = PROJECT_ROOT / "results" / "section3_kmeans"
CF_DIR = PROJECT_ROOT / "results" / "section3_cluster_vs_global_cf"
BR_DIR = PROJECT_ROOT / "results" / "section3_boundary_relaxation"
OUT_DIR = PROJECT_ROOT / "results" / "section3_neighbor_preservation"


# ===========================================================================
# Loading shared inputs (read-only)
# ===========================================================================
def load_cluster_assignments(split):
    """Load Stage-1 K-means labels for every tested K and validate alignment with the fixed split."""
    summary_path = KMEANS_DIR / "kmeans_experiment_summary.json"
    assign_path = KMEANS_DIR / "cluster_assignments_all_k.csv"
    if not summary_path.exists() or not assign_path.exists():
        raise FileNotFoundError("Stage-1 K-means outputs are missing in results/section3_kmeans/. "
                                "Pull the latest main branch (do not regenerate them).")
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)
    main_k = int(summary["recommended_k_for_followup_cf"])

    df = pd.read_csv(assign_path)
    df = df.sort_values("user_idx").reset_index(drop=True)
    if not np.array_equal(df["user_idx"].to_numpy(), np.arange(split.n_users)):
        raise ValueError("Cluster assignment user_idx values do not match the split indexing.")
    if not np.array_equal(df["user_id"].to_numpy(), split.user_ids):
        raise ValueError("Cluster assignment user_id values do not match split.user_ids.")
    labels_by_k = {int(c.replace("cluster_k", "")): df[c].to_numpy(dtype=np.int32)
                   for c in df.columns if c.startswith("cluster_k")}
    if main_k not in labels_by_k:
        raise ValueError(f"No labels for the selected K={main_k}.")
    return main_k, labels_by_k


def load_targets_and_pairs(split):
    """The group's 30 target users and exactly their TEST pairs (same rule as cluster_vs_global_cf.py)."""
    if not C.TARGET_USERS_CSV.exists():
        raise FileNotFoundError(f"{C.TARGET_USERS_CSV} not found. Pull main; do not regenerate it.")
    targets = pd.read_csv(C.TARGET_USERS_CSV)
    if len(targets) != C.N_TARGET_USERS:
        raise ValueError(f"Expected {C.N_TARGET_USERS} target users, found {len(targets)}.")
    target_ids = targets["user_idx"].to_numpy(dtype=np.int64)
    if not np.array_equal(split.user_ids[target_ids], targets["user_id"].to_numpy()):
        raise ValueError("target_users.csv does not match split.user_ids.")
    test_u, test_i, test_r = split.pairs("test")
    keep = np.isin(test_u, target_ids)
    return targets, target_ids, test_u[keep], test_i[keep], test_r[keep]


# ===========================================================================
# Neighbour construction (re-uses the shared similarity helpers)
# ===========================================================================
def make_neighborhood(res, row, positions, ranked):
    """Neighborhood object compatible with utils.prediction.predict_pairs."""
    return Neighborhood(ids=res.cand_ids[positions], sims=ranked[positions],
                        orig_sims=res.sim[row][positions], n_common=res.n_common[row, positions])


def build_neighbor_sets(res, labels):
    """
    For every target return: discounted similarity row, global top-K_PREDICT positions and
    strict (same-cluster) top-K_PREDICT positions. Strict similarities are exactly the global
    ones restricted to same-cluster candidates (a pairwise similarity does not depend on the
    clustering), which is verified against the group's separately computed cluster results.
    """
    out = {}
    for row, t in enumerate(res.target_ids):
        t = int(t)
        ranked = apply_discount(res.sim[row], res.n_common[row], BETA)       # NaN stays NaN
        g_pos = rank_positions(ranked, res.cand_ids, K_PREDICT)
        in_cluster = labels == labels[t]
        ranked_strict = np.where(in_cluster, ranked, np.nan)
        s_pos = rank_positions(ranked_strict, res.cand_ids, K_PREDICT)
        out[t] = {"row": row, "ranked": ranked, "g_pos": g_pos, "s_pos": s_pos, "ranked_strict": ranked_strict}
    return out


def np_values(cand_ids_ranked, sims_ranked, labels, t, k):
    """NP@k, weighted NP@k and listed count for one target. Denominator is k (assignment definition)."""
    ids, sims = cand_ids_ranked[:k], sims_ranked[:k]
    same = labels[ids] == labels[t]                     # target itself can never be its own neighbour
    n_same = int(same.sum())
    weighted = float(sims[same].sum() / sims.sum()) if len(sims) and sims.sum() > 0 else np.nan
    return n_same / k, weighted, len(ids), same


# ===========================================================================
# Tasks 1-5
# ===========================================================================
def tasks_1_to_5(targets, sets, res, labels, main_k, M, user_ids):
    detail_rows, user_rows = [], []
    for _, trow in targets.iterrows():
        t = int(trow["user_idx"])
        s = sets[t]
        ids = res.cand_ids[s["g_pos"]]
        sims = s["ranked"][s["g_pos"]]
        orig = res.sim[s["row"]][s["g_pos"]]
        ncom = res.n_common[s["row"]][s["g_pos"]]
        np10, w10, n10, same10 = np_values(ids, sims, labels, t, NP_K)
        np40, w40, n40, _ = np_values(ids, sims, labels, t, K_PREDICT)
        cluster_size = int((labels == labels[t]).sum())          # includes the target
        for rank in range(min(NP_K, len(ids))):
            detail_rows.append({
                "target_user_idx": t, "target_user_id": int(trow["user_id"]), "activity_group": trow["group"],
                "target_cluster": int(labels[t]), "rank": rank + 1,
                "neighbor_user_idx": int(ids[rank]), "neighbor_user_id": int(user_ids[ids[rank]]),
                "discounted_similarity": float(sims[rank]), "original_similarity": float(orig[rank]),
                "n_common": int(ncom[rank]), "neighbor_cluster": int(labels[ids[rank]]),
                "in_target_cluster": bool(same10[rank]),
            })
        user_rows.append({
            "user_idx": t, "user_id": int(trow["user_id"]), "activity_group": trow["group"],
            "n_train": int(trow["n_train"]), "n_test": int(trow["n_test"]),
            "cluster": int(labels[t]), "cluster_size_excluding_target": cluster_size - 1,
            "candidate_share_kept_pct": 100.0 * (cluster_size - 1) / (M - 1),
            "n_global_neighbors_listed_top10": n10, "np10": np10, "np10_weighted_by_similarity": w10,
            "top10_similarity_mass_lost": float(sims[:NP_K][~same10].sum()),
            "preserved_neighbors_in_top10": int(round(np10 * NP_K)),
            "n_global_neighbors_listed_top40": n40, "np40": np40, "np40_weighted_by_similarity": w40,
        })
    detail = pd.DataFrame(detail_rows)
    per_user = pd.DataFrame(user_rows)
    # Many targets can tie at the minimum, so the five "lowest" users are chosen by a documented, deterministic rule:
    # lowest NP@10, then lowest NP@40, then the LARGEST similarity mass of excluded top-10 neighbours, then user index.
    lowest = (per_user.sort_values(["np10", "np40", "top10_similarity_mass_lost", "user_idx"],
                                   ascending=[True, True, False, True]).head(N_LOWEST).reset_index(drop=True))
    n_tied = int((per_user["np10"] == per_user["np10"].min()).sum())
    summary = {
        "selected_kmeans_k": int(main_k), "neighbors_k": NP_K,
        "average_np10": float(per_user["np10"].mean()), "median_np10": float(per_user["np10"].median()),
        "std_np10": float(per_user["np10"].std(ddof=0)), "min_np10": float(per_user["np10"].min()),
        "max_np10": float(per_user["np10"].max()),
        "average_np10_weighted_by_similarity": float(per_user["np10_weighted_by_similarity"].mean()),
        "average_np40": float(per_user["np40"].mean()),
        "average_candidate_share_kept_pct": float(per_user["candidate_share_kept_pct"].mean()),
        "n_targets_with_np10_zero": int((per_user["np10"] == 0).sum()),
        "n_targets_with_np10_below_0_5": int((per_user["np10"] < 0.5).sum()),
        "by_activity_group": {g: {"n": int(len(d)), "average_np10": float(d["np10"].mean())}
                              for g, d in per_user.groupby("activity_group")},
        "n_targets_tied_at_minimum_np10": n_tied,
        "lowest5_selection_rule": "ascending NP@10, then ascending NP@40, then descending similarity mass of excluded "
                                  "top-10 neighbours, then ascending user index",
        "targets_with_fewer_than_10_global_neighbors": int((per_user["n_global_neighbors_listed_top10"] < NP_K).sum()),
    }
    return detail, per_user, lowest, summary


# ===========================================================================
# Predictions: global vs strict (Tasks 6-7)
# ===========================================================================
def predict_global_and_strict(res, sets, R_train, means, test_u, test_i, test_r):
    global_nb, strict_nb = {}, {}
    for t, s in sets.items():
        global_nb[t] = make_neighborhood(res, s["row"], s["g_pos"], s["ranked"])
        strict_nb[t] = make_neighborhood(res, s["row"], s["s_pos"], s["ranked_strict"])
    g = predict_pairs(R_train, means, test_u, test_i, test_r, global_nb, clip=False)
    st = predict_pairs(R_train, means, test_u, test_i, test_r, strict_nb, clip=False)
    return g, st


def crosscheck_saved_predictions(g, st):
    """Compare re-derived predictions with the group's saved Part-1 predictions (if available)."""
    path = CF_DIR / "global_vs_cluster_predictions.csv"
    if not path.exists():
        return {"performed": False, "reason": f"{path.name} not found"}
    saved = pd.read_csv(path)
    report = {"performed": True, "tolerance": CROSSCHECK_ATOL, "passed": True}
    for name, mine in (("global_cf", g), ("cluster_restricted_cf", st)):
        sv = saved[saved["method"] == name].reset_index(drop=True)
        ok_shape = len(sv) == len(mine)
        entry = {"rows_saved": int(len(sv)), "rows_mine": int(len(mine)), "same_row_count": bool(ok_shape)}
        if ok_shape:
            same_pairs = bool((sv["user"].to_numpy() == mine["user"].to_numpy()).all()
                              and (sv["item"].to_numpy() == mine["item"].to_numpy()).all())
            a, b = sv["pred"].to_numpy(float), mine["pred"].to_numpy(float)
            nan_same = bool(np.array_equal(np.isnan(a), np.isnan(b)))
            both = ~np.isnan(a) & ~np.isnan(b)
            maxdiff = float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0
            entry.update({"same_pairs": same_pairs, "same_nan_pattern": nan_same, "max_abs_diff": maxdiff,
                          "passed": bool(same_pairs and nan_same and maxdiff <= CROSSCHECK_ATOL)})
        else:
            entry["passed"] = False
        report[name] = entry
        report["passed"] = bool(report["passed"] and entry["passed"])
    return report


def pair_level_frame(g, st):
    """One row per requested test pair with both methods side by side."""
    df = pd.DataFrame({"user": g["user"], "item": g["item"], "actual": g["actual"],
                       "pred_global": g["pred"], "pred_strict": st["pred"],
                       "status_global": g["status"], "status_strict": st["status"],
                       "n_used_global": g["n_used"], "n_used_strict": st["n_used"]})
    df["abs_err_global"] = (df["actual"] - df["pred_global"]).abs()
    df["abs_err_strict"] = (df["actual"] - df["pred_strict"]).abs()
    df["both_predicted"] = df["pred_global"].notna() & df["pred_strict"].notna()
    df["delta_abs_error_strict_minus_global"] = np.where(df["both_predicted"], df["abs_err_strict"] - df["abs_err_global"], np.nan)
    return df


def per_user_comparison(pairs, per_user):
    rows = []
    for u, grp in pairs.groupby("user"):
        com = grp[grp["both_predicted"]]
        mg = compute_metrics(grp["actual"], grp["pred_global"])
        ms = compute_metrics(grp["actual"], grp["pred_strict"])
        rows.append({
            "user_idx": int(u), "n_requested": int(len(grp)),
            "global_n_predicted": mg["n_predicted"], "global_coverage_pct": mg["coverage_pct"],
            "global_mae_all_predicted": mg["mae"], "global_rmse_all_predicted": mg["rmse"],
            "strict_n_predicted": ms["n_predicted"], "strict_coverage_pct": ms["coverage_pct"],
            "strict_mae_all_predicted": ms["mae"], "strict_rmse_all_predicted": ms["rmse"],
            "n_common_pairs": int(len(com)),
            "global_mae_common": float(com["abs_err_global"].mean()) if len(com) else np.nan,
            "strict_mae_common": float(com["abs_err_strict"].mean()) if len(com) else np.nan,
        })
    out = pd.DataFrame(rows)
    out["delta_mae_common_strict_minus_global"] = out["strict_mae_common"] - out["global_mae_common"]
    out["coverage_change_pp_strict_minus_global"] = out["strict_coverage_pct"] - out["global_coverage_pct"]
    return per_user.merge(out, on="user_idx", how="left")


def association_tests(table):
    """T7: Spearman correlations between neighbour preservation and error measures over the 30 targets."""
    results = {}
    for np_col in ("np10", "np40"):
        for y_col in ("delta_mae_common_strict_minus_global", "strict_mae_common", "coverage_change_pp_strict_minus_global"):
            d = table[[np_col, y_col]].dropna()
            if len(d) >= 3 and d[np_col].nunique() > 1 and d[y_col].nunique() > 1:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    rho, p = spearmanr(d[np_col], d[y_col])
                results[f"{np_col}_vs_{y_col}"] = {"n_users": int(len(d)), "spearman_rho": float(rho), "p_value": float(p)}
            else:
                results[f"{np_col}_vs_{y_col}"] = {"n_users": int(len(d)), "spearman_rho": None, "p_value": None}
    return results


# ===========================================================================
# Q3.5 and Q3.8
# ===========================================================================
def q35_cross_cluster(targets, sets, res, labels):
    rows = []
    for _, trow in targets.iterrows():
        t = int(trow["user_idx"])
        s = sets[t]
        ranked = s["ranked"]
        inc = labels == labels[t]
        out_vals = np.where(~inc, ranked, np.nan)
        in_vals = np.where(inc, ranked, np.nan)
        strict_top = s["ranked_strict"][s["s_pos"]]
        tenth_in = float(strict_top[NP_K - 1]) if len(strict_top) >= NP_K else np.nan
        if np.isfinite(out_vals).any():
            best_out_pos = int(np.nanargmax(out_vals))
            best_out, best_out_id = float(out_vals[best_out_pos]), int(res.cand_ids[best_out_pos])
        else:
            best_out, best_out_id = np.nan, -1
        best_in = float(np.nanmax(in_vals)) if np.isfinite(in_vals).any() else np.nan
        n_out_above = int(np.sum(out_vals > tenth_in)) if np.isfinite(tenth_in) else 0
        rows.append({"target_user_idx": t, "target_cluster": int(labels[t]),
                     "best_in_cluster_similarity": best_in, "tenth_best_in_cluster_similarity": tenth_in,
                     "best_out_of_cluster_similarity": best_out, "best_out_of_cluster_user_idx": best_out_id,
                     "best_out_of_cluster_cluster": int(labels[best_out_id]) if best_out_id >= 0 else -1,
                     "n_out_of_cluster_users_above_tenth_in_cluster": n_out_above,
                     "out_beats_best_in_cluster": bool(np.isfinite(best_out) and np.isfinite(best_in) and best_out > best_in),
                     "out_beats_tenth_in_cluster": bool(n_out_above > 0)})
    return pd.DataFrame(rows)


def q38_vs_k(targets, sets, res, labels_by_k, M):
    rows = []
    for k_clusters in sorted(labels_by_k):
        lab = labels_by_k[k_clusters]
        np10s, np40s, w10s, kept = [], [], [], []
        for t in targets["user_idx"].astype(int):
            s = sets[t]
            ids = res.cand_ids[s["g_pos"]]
            sims = s["ranked"][s["g_pos"]]
            n10, w10, _, _ = np_values(ids, sims, lab, t, NP_K)
            n40, _, _, _ = np_values(ids, sims, lab, t, K_PREDICT)
            np10s.append(n10); np40s.append(n40); w10s.append(w10)
            kept.append(100.0 * ((lab == lab[t]).sum() - 1) / (M - 1))
        sizes = np.bincount(lab)
        rows.append({"n_clusters_K": int(k_clusters), "average_np10": float(np.mean(np10s)),
                     "min_np10": float(np.min(np10s)), "max_np10": float(np.max(np10s)),
                     "average_np10_weighted": float(np.nanmean(w10s)), "average_np40": float(np.mean(np40s)),
                     "average_probability_top10_neighbor_excluded": float(1 - np.mean(np10s)),
                     "average_candidate_share_kept_pct": float(np.mean(kept)),
                     "random_assignment_expected_np_pct": float(np.mean(kept)),
                     "np10_lift_over_random": float(100 * np.mean(np10s) / np.mean(kept)) if np.mean(kept) > 0 else np.nan,
                     "min_cluster_size": int(sizes.min()), "max_cluster_size": int(sizes.max()),
                     "n_targets_with_np10_zero": int(np.sum(np.array(np10s) == 0))})
    return pd.DataFrame(rows)


# ===========================================================================
# Read-only reference to the existing boundary-relaxation experiment (Q3.7, Tasks 8-9)
# ===========================================================================
def boundary_reference():
    """Reads results/section3_boundary_relaxation/ (never writes there)."""
    pred_path, metric_path = BR_DIR / "test_predictions.csv", BR_DIR / "test_metrics.csv"
    if not pred_path.exists() or not metric_path.exists():
        return None, None, {"available": False, "reason": "results/section3_boundary_relaxation/ not found"}
    preds = pd.read_csv(pred_path, usecols=["user", "item", "actual", "pred", "method"])
    wide = preds.pivot(index=["user", "item"], columns="method", values="pred")
    wide["actual"] = preds.groupby(["user", "item"])["actual"].first()
    wide = wide.reset_index()
    need = {"strict_cf", "boundary_relaxed_cf"}
    if not need.issubset(wide.columns):
        return None, None, {"available": False, "reason": f"methods missing: {need - set(wide.columns)}"}
    both = wide["strict_cf"].notna() & wide["boundary_relaxed_cf"].notna()
    e_s = (wide["actual"] - wide["strict_cf"]).abs()
    e_r = (wide["actual"] - wide["boundary_relaxed_cf"]).abs()
    d = (e_r - e_s)[both]
    pair = {"available": True, "pairs_requested": int(len(wide)),
            "pairs_predicted_by_both": int(both.sum()),
            "pairs_relaxed_better": int((d < -1e-12).sum()), "pairs_relaxed_worse": int((d > 1e-12).sum()),
            "pairs_unchanged": int((d.abs() <= 1e-12).sum()),
            "share_relaxed_better_pct": float(100 * (d < -1e-12).mean()) if len(d) else np.nan,
            "share_relaxed_worse_pct": float(100 * (d > 1e-12).mean()) if len(d) else np.nan,
            "mae_strict_common": float(e_s[both].mean()), "mae_relaxed_common": float(e_r[both].mean()),
            "coverage_strict_pct": float(100 * wide["strict_cf"].notna().mean()),
            "coverage_relaxed_pct": float(100 * wide["boundary_relaxed_cf"].notna().mean())}
    # per-user comparison on common pairs
    tmp = pd.DataFrame({"user": wide["user"][both], "es": e_s[both], "er": e_r[both]})
    pu = tmp.groupby("user").mean()
    pair["users_relaxed_better"] = int((pu["er"] < pu["es"] - 1e-12).sum())
    pair["users_relaxed_worse"] = int((pu["er"] > pu["es"] + 1e-12).sum())
    pair["users_compared"] = int(len(pu))
    metrics = pd.read_csv(metric_path)
    keep = [c for c in ("method", "n_requested", "n_predicted", "coverage_pct", "mae", "rmse",
                        "similarity_pairwise_comparisons", "comparisons_with_overlap",
                        "similarity_total_seconds", "prediction_seconds") if c in metrics.columns]
    ref = metrics[keep].copy()
    sel_path = BR_DIR / "selected_configuration.json"
    if sel_path.exists():
        with open(sel_path, "r", encoding="utf-8") as f:
            pair["selected_configuration"] = json.load(f)
    return ref, pu.reset_index(), pair


# ===========================================================================
# Plots
# ===========================================================================
def make_plots(per_user, assoc_table, qk, main_k):
    colors = {"low": "tab:blue", "medium": "tab:orange", "high": "tab:green"}
    d = per_user.sort_values(["np10", "user_idx"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(np.arange(len(d)), d["np10"], color=[colors.get(g, "grey") for g in d["activity_group"]])
    ax.axhline(per_user["np10"].mean(), color="k", ls="--", lw=1, label=f"mean NP@10 = {per_user['np10'].mean():.3f}")
    ax.set_xticks(np.arange(len(d))); ax.set_xticklabels(d["user_idx"].astype(str), rotation=90, fontsize=7)
    ax.set_xlabel("Target user (matrix index), sorted by NP@10"); ax.set_ylabel("NP@10")
    ax.set_title(f"Neighbor preservation NP@10 per target user (K-means K={main_k})")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    ax.legend(handles + [ax.lines[0]], [f"{g} activity" for g in colors] + [ax.lines[0].get_label()], fontsize=8)
    fig.tight_layout(); fig.savefig(OUT_DIR / "np10_per_user.png", dpi=150); plt.close(fig)

    t = assoc_table.dropna(subset=["delta_mae_common_strict_minus_global"])
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.scatter(t["np10"], t["delta_mae_common_strict_minus_global"],
               c=[colors.get(g, "grey") for g in t["activity_group"]], s=45)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("NP@10 of the target user"); ax.set_ylabel("MAE(strict cluster) - MAE(global), common pairs")
    ax.set_title("Is low neighbor preservation associated with larger error?\n(negative = cluster-restricted CF more accurate)")
    fig.tight_layout(); fig.savefig(OUT_DIR / "np10_vs_error_change.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(qk["n_clusters_K"], qk["average_np10"], "o-", label="average NP@10")
    ax.plot(qk["n_clusters_K"], qk["average_np40"], "s-", label="average NP@40")
    ax.plot(qk["n_clusters_K"], qk["average_candidate_share_kept_pct"] / 100, "^--", label="share of candidates kept (= random-assignment NP)")
    ax.set_xlabel("Number of K-means clusters (K)"); ax.set_ylabel("Fraction preserved")
    ax.set_title("Neighbor preservation versus number of clusters")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(OUT_DIR / "np_vs_number_of_clusters.png", dpi=150); plt.close(fig)


# ===========================================================================
# Answers (numbers from this run; wording is conditional on the results)
# ===========================================================================
def _lift_sentence(lift):
    """Wording for how much better than random assignment the clustering preserves neighbours."""
    if not np.isfinite(lift):
        return "."
    if lift >= 1.5:
        return f", so the clustering keeps similar users together better than chance (lift {lift:.2f}x)."
    if lift > 1.05:
        return f", so the clustering is only slightly better than chance (lift {lift:.2f}x)."
    return f", so the clustering preserves no more neighbours than a random assignment would (lift {lift:.2f}x)."


def write_answers(main_k, summary, lowest, assoc, q35, qk, ov, bpair, crosscheck):
    f = lambda x, n=3: "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{n}f}"
    L = ["# Section 3 Part 2 - Q3.5 to Q3.8 (generated from the executed run)\n",
         f"Setting: mean-centered cosine, beta={BETA}, K-means K={main_k}, NP@10 over the top-{NP_K} global neighbours of the 30 target users.\n"]
    L.append("## Q3.5 Can two users in different clusters be more similar than two users in the same cluster?\n")
    n_out10 = int(q35["out_beats_tenth_in_cluster"].sum()); n_out1 = int(q35["out_beats_best_in_cluster"].sum())
    L.append("**Yes.** K-means groups users by only three summary features (mean rating, log rating count, rating standard deviation) "
             "and never looks at WHICH items were rated, whereas the similarity does. Two users can therefore share many similar ratings "
             "yet fall in different clusters.\n")
    L.append(f"In this data: for {n_out10} of {len(q35)} targets at least one out-of-cluster user is more similar to the target than its "
             f"10th most similar in-cluster neighbour, and for {n_out1} targets the single most similar user lies outside the target's cluster "
             f"(`q35_cross_cluster_similarity.csv`). Average NP@10 is {f(summary['average_np10'])}, so on average "
             f"{f(100 * (1 - summary['average_np10']), 1)}% of the global top-10 neighbours are in other clusters.\n")
    L.append("## Q3.6 If clustering removes 80% of candidate neighbours but preserves only 40% of the top-10, is that necessarily a good trade-off?\n")
    L.append("**No.** Preservation alone does not decide it; accuracy, coverage and cost must be weighed together. "
             f"Here, K={main_k} keeps on average {f(summary['average_candidate_share_kept_pct'], 2)}% of the candidates per target and preserves "
             f"{f(100 * summary['average_np10'], 1)}% of the top-10 neighbours (NP@10 = {f(summary['average_np10'])}). A random assignment of users "
             f"to clusters would be expected to preserve only about {f(summary['average_candidate_share_kept_pct'], 2)}%"
             + _lift_sentence(100 * summary['average_np10'] / summary['average_candidate_share_kept_pct']
                              if summary['average_candidate_share_kept_pct'] > 0 else np.nan) + "\n")
    key = "np10_vs_delta_mae_common_strict_minus_global"
    a = assoc.get(key, {})
    L.append(f"Whether lost neighbours matter for accuracy is measured in Task 7: Spearman(NP@10, MAE change strict - global on common pairs) = "
             f"{f(a.get('spearman_rho'))} (n = {a.get('n_users')}, p = {f(a.get('p_value'))}). "
             + (f"{summary['n_targets_with_np10_zero']} of the {a.get('n_users')} targets have NP@10 = 0, so this correlation rests mainly on the "
                f"remaining {a.get('n_users', 0) - summary['n_targets_with_np10_zero']} targets with some preservation. ")
             + ("The correlation is not statistically distinguishable from zero in this sample of 30 targets. " if a.get('p_value') is not None and a['p_value'] > 0.05 else "")
             + "A trade-off is good only if the measured MAE/RMSE and coverage are acceptable for the saved computation savings.\n")
    L.append("## Q3.7 Does restoring the excluded neighbours always improve prediction accuracy?\n")
    if bpair.get("available") and bpair["pairs_relaxed_worse"] == 0 and bpair["users_relaxed_worse"] == 0:
        L.append("In the existing test it did not hurt any pair, but nothing guarantees this in general: extra neighbours can be less similar "
                 "or come from other clusters and add noise.\n")
    else:
        L.append("**No.** More neighbours add more rating evidence but also add less similar and out-of-cluster users that can add noise.\n")
    if bpair.get("available"):
        L.append(f"Evidence from the existing boundary-relaxation test (read-only): on the {bpair['pairs_predicted_by_both']} pairs predicted by both strict "
                 f"and relaxed CF, the relaxed neighbourhood was better for {f(bpair['share_relaxed_better_pct'], 1)}% of pairs and worse for "
                 f"{f(bpair['share_relaxed_worse_pct'], 1)}%; per user it was better for {bpair['users_relaxed_better']} and worse for "
                 f"{bpair['users_relaxed_worse']} of {bpair['users_compared']} users. Common-pair MAE: strict {f(bpair['mae_strict_common'], 4)} vs relaxed "
                 f"{f(bpair['mae_relaxed_common'], 4)}; coverage: strict {f(bpair['coverage_strict_pct'], 2)}% vs relaxed {f(bpair['coverage_relaxed_pct'], 2)}%.\n")
    else:
        L.append(f"(The boundary-relaxation results were not available: {bpair.get('reason')}.)\n")
    L.append("## Q3.8 How does the number of clusters affect the probability of excluding useful neighbours?\n")
    first, last = qk.iloc[0], qk.iloc[-1]
    mono = bool(np.all(np.diff(qk["average_np10"].to_numpy()) <= 1e-12))
    L.append(f"Average NP@10 goes from {f(first['average_np10'])} at K={int(first['n_clusters_K'])} to {f(last['average_np10'])} at K={int(last['n_clusters_K'])}; "
             f"the probability that a top-10 neighbour is excluded therefore rises from {f(first['average_probability_top10_neighbor_excluded'])} to "
             f"{f(last['average_probability_top10_neighbor_excluded'])}. "
             + ("NP@10 decreases monotonically with K in this run. " if mono else "NP@10 does not decrease strictly monotonically with K in this run (K-means solutions for different K are separate fits). ")
             + "More clusters mean smaller clusters, so a fixed neighbour is more likely to fall in another cluster; the share of candidates kept falls from "
             f"{f(first['average_candidate_share_kept_pct'], 2)}% to {f(last['average_candidate_share_kept_pct'], 2)}%. "
             f"Compared with a random assignment (which would preserve the same share as the share of candidates kept), the lift of NP@10 is "
             f"{f(first['np10_lift_over_random'], 2)}x at K={int(first['n_clusters_K'])} and {f(last['np10_lift_over_random'], 2)}x at K={int(last['n_clusters_K'])} "
             f"(range {f(qk['np10_lift_over_random'].min(), 2)}x to {f(qk['np10_lift_over_random'].max(), 2)}x; below 1x means worse than chance); "
             "see `np_vs_number_of_clusters.csv`.\n")
    L.append("## Verification\n")
    L.append("Re-derived global and strict predictions vs the group's saved Part-1 predictions: "
             + (f"{'PASSED' if crosscheck.get('passed') else 'FAILED'} (tolerance {CROSSCHECK_ATOL})." if crosscheck.get('performed') else f"not performed ({crosscheck.get('reason')}).") + "\n")
    (OUT_DIR / "q3_5_to_q3_8_answers.md").write_text("\n".join(L), encoding="utf-8")


# ===========================================================================
def main():
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 72 + "\nSECTION 3 PART 2 - NEIGHBOR PRESERVATION (NP@10)\n" + "=" * 72)

    split = get_split(force=False)
    main_k, labels_by_k = load_cluster_assignments(split)
    labels = labels_by_k[main_k]
    if main_k != EXPECTED_CLUSTER_K:
        print(f"[warning] selected K is {main_k}, the group expected {EXPECTED_CLUSTER_K}.")
    targets, target_ids, test_u, test_i, test_r = load_targets_and_pairs(split)
    R_train = split.matrix("train")
    M = split.n_users
    means = get_user_means(R_train)
    print(f"Users={M:,} | targets={len(target_ids)} | target test pairs={len(test_u)} | K-means K={main_k}")

    engine = UserSimilarityEngine(R_train)
    res = engine.compute(R_train[target_ids], target_ids, methods=(SIMILARITY_METHOD,), chunk=CHUNK_SIZE)[SIMILARITY_METHOD]
    sets = build_neighbor_sets(res, labels)

    detail, per_user, lowest, summary = tasks_1_to_5(targets, sets, res, labels, main_k, M, split.user_ids)
    detail.to_csv(OUT_DIR / "global_top10_neighbors_with_clusters.csv", index=False)
    per_user.to_csv(OUT_DIR / "np10_per_user.csv", index=False)
    lowest.to_csv(OUT_DIR / "lowest5_np10_users.csv", index=False)
    with open(OUT_DIR / "np10_summary.json", "w", encoding="utf-8") as fjs:
        json.dump(summary, fjs, indent=2)
    print(f"Average NP@10 = {summary['average_np10']:.4f}  (min {summary['min_np10']:.2f}, max {summary['max_np10']:.2f}); "
          f"candidates kept = {summary['average_candidate_share_kept_pct']:.2f}%")

    g, st = predict_global_and_strict(res, sets, R_train, means, test_u, test_i, test_r)
    crosscheck = crosscheck_saved_predictions(g, st)
    print("Crosscheck vs saved Part-1 predictions:", crosscheck if not crosscheck.get("performed") else ("PASSED" if crosscheck["passed"] else "FAILED"))
    pairs = pair_level_frame(g, st)
    table = per_user_comparison(pairs, per_user)
    table.to_csv(OUT_DIR / "np10_vs_prediction_error_all_targets.csv", index=False)
    assoc = association_tests(table)
    with open(OUT_DIR / "np10_error_association.json", "w", encoding="utf-8") as fjs:
        json.dump(assoc, fjs, indent=2)

    low_users = lowest["user_idx"].to_numpy()
    table[table["user_idx"].isin(low_users)].set_index("user_idx").loc[low_users].reset_index().to_csv(
        OUT_DIR / "lowest5_global_vs_cluster_comparison.csv", index=False)
    pairs[pairs["user"].isin(low_users)].to_csv(OUT_DIR / "lowest5_pair_predictions.csv", index=False)

    q35 = q35_cross_cluster(targets, sets, res, labels)
    q35.to_csv(OUT_DIR / "q35_cross_cluster_similarity.csv", index=False)
    qk = q38_vs_k(targets, sets, res, labels_by_k, M)
    qk.to_csv(OUT_DIR / "np_vs_number_of_clusters.csv", index=False)

    ref, ref_users, bpair = boundary_reference()
    if ref is not None:
        ref.to_csv(OUT_DIR / "strict_vs_relaxed_reference_from_boundary_relaxation.csv", index=False)
    with open(OUT_DIR / "q37_boundary_relaxation_reference.json", "w", encoding="utf-8") as fjs:
        json.dump(bpair, fjs, indent=2, default=float)

    overall = {"global": compute_metrics(pairs["actual"], pairs["pred_global"]),
               "strict_cluster": compute_metrics(pairs["actual"], pairs["pred_strict"])}
    com = pairs[pairs["both_predicted"]]
    overall["common_pairs"] = {"n": int(len(com)), "mae_global": float(com["abs_err_global"].mean()),
                               "mae_strict": float(com["abs_err_strict"].mean())}
    make_plots(per_user, table, qk, main_k)
    write_answers(main_k, summary, lowest, assoc, q35, qk, overall, bpair, crosscheck)

    meta = {"seed": int(C.SEED), "similarity": SIMILARITY_METHOD, "beta": BETA, "prediction_neighborhood_k": K_PREDICT,
            "np_k": NP_K, "selected_kmeans_k": main_k, "n_target_users": int(len(target_ids)),
            "n_target_test_pairs": int(len(test_u)), "data_used": "training matrix for similarities, neighbours and predictions; "
            "target-user TEST pairs only to evaluate; no parameter tuned here",
            "crosscheck_vs_saved_part1_predictions": crosscheck, "overall_metrics": overall,
            "elapsed_seconds": round(time.perf_counter() - t_start, 2)}
    with open(OUT_DIR / "run_metadata.json", "w", encoding="utf-8") as fjs:
        json.dump(meta, fjs, indent=2, default=float)
    print(f"\nOutputs saved in: {OUT_DIR}\nElapsed: {meta['elapsed_seconds']} s")


if __name__ == "__main__":
    main()
