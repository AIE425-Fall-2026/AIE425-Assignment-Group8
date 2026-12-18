# Course: AIE425 - Intelligent Recommender Systems (Fall 2026-2027)
# Assignment: Neighborhood-Based Collaborative Filtering and Clustering-Based CF
# Group: 8
# Group Members:
# 1. Mostafa Karam Yehia - 222101620
# 2. Mohamed Mahmoud Ghalwash - 222101431
# 3. Amr Wael Abdelrazek Abdelaal Mohamed - 222101121

"""
AIE425 Intelligent Recommender Systems - Fall 2026-2027 - Group 8
Assignment 1 | Section 1, Part 2: Co-Rating Evidence and Similarity Reliability

File  : section1_statistical_analysis/s1p2_corating_analysis.py

What this script does (assignment Tasks 1-7, Questions Q1.4-Q1.6)
-----------------------------------------------------------------
T1  co-rated item counts between every selected target user and every eligible candidate
T2  >=5 low-overlap / high raw-cosine pairs
T3  5 high-overlap pairs and their similarity values
T4  Jaccard similarity of the selected pairs (sets of rated items)
T5  scatter plot: raw cosine vs number of co-rated items (low vs high overlap distinguished)
T6  do high cosine and high Jaccard necessarily occur together?
T7  high agreement on common items but low overlap relative to complete histories
Q1.4 / Q1.5 / Q1.6  mathematical demonstrations + counterexamples found in the data
Five documented counterexamples + short diagnostic conclusion (required Section 1 outputs).

Protocol (shared with the group, NOT changed here)
--------------------------------------------------
* seed 425, the existing fixed split; ONLY TRAINING ratings are used (no validation/test leakage)
* the matrix uses zero-based contiguous indices; split.user_ids maps index -> MovieLens user ID
* missing ratings are NEVER treated as zero; undefined values are kept explicit (NaN)
* full precision internally, rounding only when writing presentation tables

Equations (stated explicitly, as required by assignment section 7)
-------------------------------------------------------------------
Let I_u be the set of items user u rated in TRAINING, C = I_a & I_b the co-rated items.
  overlap(a,b)         = |C|
  cosine_common(a,b)   = sum_{i in C} r_ai r_bi / ( sqrt(sum_C r_ai^2) * sqrt(sum_C r_bi^2) )
        -> PRIMARY "raw cosine": norms over the CO-RATED items only (no zero-filling of missing).
  cosine_full(a,b)     = sum_{i in C} r_ai r_bi / ( ||r_a|| * ||r_b|| )   (norms over full histories)
        -> reported only as a convention-sensitivity check.
  jaccard(a,b)         = |I_a & I_b| / |I_a | I_b|
  overlap_coef(a,b)    = |C| / min(|I_a|, |I_b|)       (overlap relative to the smaller history)
  mad_common(a,b)      = mean_{i in C} |r_ai - r_bi|   (rating disagreement on common items)

Convention check (done against utils/similarity.py): the group's `raw_cosine` uses numerator sum_C r_a r_b and
squared norms over the CO-RATED items only, requires >= 1 common item (config.MIN_COMMON) and excludes the user
itself. This is exactly `cosine_common`, so it is the primary cosine here. At run time the script re-computes
overlap and raw cosine with the shared `UserSimilarityEngine` and asserts they agree (crosscheck).
"Eligible candidate" = any user other than the target with >= 1 co-rated TRAINING item (same rule as the engine).

Run (from the project root, in the VS Code terminal):
    py section1_statistical_analysis/s1p2_corating_analysis.py
    py section1_statistical_analysis/s1p2_corating_analysis.py --skip-crosscheck   # faster, no engine check
    py section1_statistical_analysis/s1p2_corating_analysis.py --selftest          # synthetic smoke test
Outputs: results/section1_part2_corating/   (nothing in utils/ or other results folders is touched)
"""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp

# ----------------------------------------------------------------------------------------------
# Paths (relative to this file, never absolute)
# ----------------------------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "section1_part2_corating"

# ----------------------------------------------------------------------------------------------
# Experiment definitions (documented, reproducible)
# ----------------------------------------------------------------------------------------------
SEED = 425                      # shared project seed
COSINE_PRIMARY = "cosine_common"  # or "cosine_full"  (see header)
HIGH_COSINE = 0.99              # "high raw cosine"
LOW_OVERLAP_MIN = 2             # overlap = 1 is trivially cos = 1, so it is reported but not selected
LOW_OVERLAP_MAX = 5             # "small co-rating overlap"
HIGH_OVERLAP_MIN = 30           # "substantially larger overlap" (matches the 3-vs-30 wording of Q1.5)
N_LOW_PAIRS = 10                # assignment asks for >= 5
N_HIGH_PAIRS = 5
HIGH_JACCARD_QUANTILE = 0.90    # "high Jaccard" = top 10% of all pair Jaccards (data driven)
AGREE_MAD_MAX = 0.5             # "high rating agreement on common items"
AGREE_MIN_OVERLAP = 3
REL_OVERLAP_MAX = 0.10          # "low overlap relative to complete histories"
OVERLAP_BINS = [1, 2, 3, 5, 10, 20, 30, 50, 100, 200, np.inf]
BETAS_DIAGNOSTIC = (5, 10, 20, 40)   # mirrors utils.config.BETAS (read-only reference, used only for the diagnostic)


# ==============================================================================================
# 1. SHARED CONTEXT (the only repo-specific part)
# ==============================================================================================
def load_shared_context():
    """Load the EXISTING fixed split and the saved 30 target users (read-only; nothing is re-split).

    * utils.data_loader.get_split()  -> SplitData (cached fixed split, seed 425)
    * split.matrix("train")          -> sparse users x items training matrix (zero-based indices)
    * results/target_users.csv       -> column `user_idx` = matrix index, `user_id` = MovieLens ID
    Matrix indices are never confused with MovieLens IDs: split.user_ids maps index -> ID.
    """
    from utils import config as C                      # noqa: WPS433
    from utils.data_loader import get_split            # noqa: WPS433

    split = get_split()
    R = split.matrix("train")

    if not C.TARGET_USERS_CSV.exists():
        raise FileNotFoundError(f"{C.TARGET_USERS_CSV} not found. Pull the latest main branch; "
                                "this script must not regenerate the shared target users.")
    tdf = pd.read_csv(C.TARGET_USERS_CSV)
    rows = tdf["user_idx"].to_numpy(dtype=np.int64)

    # alignment checks: the CSV must describe the same split/matrix we loaded
    if not np.array_equal(split.user_ids[rows], tdf["user_id"].to_numpy()):
        raise RuntimeError("target_users.csv user_id does not match split.user_ids[user_idx].")
    n_train = np.diff(R.indptr)
    if not np.array_equal(n_train[rows], tdf["n_train"].to_numpy()):
        raise RuntimeError("target_users.csv n_train does not match the training matrix.")
    if len(np.unique(rows)) != len(rows):
        raise RuntimeError("Duplicate target users.")

    print(f"[context] train matrix {R.shape}, nnz={R.nnz}; targets={len(rows)} "
          f"({tdf['group'].value_counts().to_dict()})")
    return {"train": R, "user_ids": np.asarray(split.user_ids), "target_rows": rows,
            "target_groups": dict(zip(rows.tolist(), tdf["group"].tolist())),
            "split_report": {k: split.report.get(k) for k in
                             ("n_ratings", "n_users", "n_items", "n_train", "n_test", "n_validation")}}


def crosscheck_with_shared_engine(R, target_rows, df, atol=1e-9):
    """Independent check: overlap and raw cosine must equal utils.similarity.UserSimilarityEngine output."""
    from utils import config as C                                   # noqa: WPS433
    from utils.similarity import UserSimilarityEngine               # noqa: WPS433

    R = sp.csr_matrix(R)
    engine = UserSimilarityEngine(R)           # candidate ids = matrix indices (user_ids=None)
    res = engine.compute(R[target_rows], target_rows, methods=[C.SIM_RAW_COSINE])[C.SIM_RAW_COSINE]
    m = R.shape[0]
    max_diff, n_checked = 0.0, 0
    for j, t in enumerate(target_rows):
        g = df[df.target_idx == t]
        ov = np.zeros(m, dtype=np.int64); ov[g.cand_idx.to_numpy()] = g.overlap.to_numpy()
        eng_ov = res.n_common[j].astype(np.int64).copy(); eng_ov[t] = 0
        if not np.array_equal(ov, eng_ov):
            raise AssertionError(f"overlap mismatch vs shared engine for target idx {t}")
        cs = np.full(m, np.nan); cs[g.cand_idx.to_numpy()] = g.cosine_common.to_numpy()
        eng_cs = res.sim[j].copy(); eng_cs[t] = np.nan
        if not np.array_equal(np.isnan(cs), np.isnan(eng_cs)):
            raise AssertionError(f"undefined-cosine pattern differs from shared engine for target idx {t}")
        ok = ~np.isnan(cs)
        d = float(np.max(np.abs(cs[ok] - eng_cs[ok]))) if ok.any() else 0.0
        if d > atol:
            raise AssertionError(f"raw cosine differs from shared engine for target idx {t}: max diff {d}")
        max_diff, n_checked = max(max_diff, d), n_checked + int(ok.sum())
    print(f"[crosscheck] matches shared UserSimilarityEngine: {n_checked} pairs, max |diff| = {max_diff:.2e}")
    return {"pairs_checked": n_checked, "max_abs_diff": max_diff, "passed": True}


def make_synthetic_context(seed=SEED, m=3000, n=800, n_targets=30):
    """Small synthetic context for --selftest only (never used for reported results)."""
    rng = np.random.default_rng(seed)
    activity = rng.pareto(1.2, size=m) * 8 + 5
    rows, cols, vals = [], [], []
    pop = rng.zipf(1.3, size=100000) % n
    for u in range(m):
        k = int(min(activity[u], n // 2))
        items = np.unique(rng.choice(pop, size=k))
        rows.extend([u] * len(items))
        cols.extend(items.tolist())
        vals.extend(rng.choice([1, 2, 3, 4, 5], size=len(items), p=[.05, .1, .25, .35, .25]))
    R = sp.csr_matrix((vals, (rows, cols)), shape=(m, n), dtype=np.float64)
    counts = np.diff(R.indptr)
    eligible = np.where(counts >= 20)[0]
    targets = np.sort(rng.choice(eligible, size=min(n_targets, len(eligible)), replace=False))
    order = np.argsort(counts[targets], kind="mergesort")
    grp = np.empty(len(targets), dtype=object)
    for g, chunk in zip(("low", "medium", "high"), np.array_split(order, 3)):
        grp[chunk] = g
    return {"train": R, "user_ids": np.arange(1, m + 1) * 7, "target_rows": targets,
            "target_groups": dict(zip(targets.tolist(), grp.tolist()))}


# ==============================================================================================
# 2. CORE COMPUTATION (pure numpy/scipy, own implementation of the maths)
# ==============================================================================================
def compute_pair_table(R, user_ids, target_rows, groups=None):
    """T1: every (target, candidate) pair with >= 1 co-rated item, with all similarity statistics."""
    R = sp.csr_matrix(R, dtype=np.float64)
    R.eliminate_zeros()
    R.sort_indices()
    m, _ = R.shape
    B = R.copy(); B.data = np.ones_like(B.data)          # rated-indicator (NOT a zero rating)
    R2 = R.copy(); R2.data = R2.data ** 2
    n_rated = np.diff(R.indptr).astype(np.int64)
    norm_full = np.sqrt(np.asarray(R2.sum(axis=1)).ravel())

    Rt, Bt, R2t = R[target_rows], B[target_rows], R2[target_rows]
    overlap = (B @ Bt.T).toarray()          # |C|                       (m x T)
    dot = (R @ Rt.T).toarray()              # sum_C r_a r_b
    sq_t = (B @ R2t.T).toarray()            # sum_C r_target^2
    sq_c = (R2 @ Bt.T).toarray()            # sum_C r_candidate^2
    coo = R.tocoo()

    frames = []
    for j, t in enumerate(target_rows):
        ov = overlap[:, j].copy()
        ov[t] = 0                            # a user is not their own neighbour
        cand = np.nonzero(ov > 0)[0]
        o = ov[cand]
        d = dot[cand, j]
        cos_common = d / np.sqrt(sq_t[cand, j] * sq_c[cand, j])
        cos_full = d / (norm_full[cand] * norm_full[t])
        jac = o / (n_rated[cand] + n_rated[t] - o)
        coef = o / np.minimum(n_rated[cand], n_rated[t])
        tv = Rt[j].toarray().ravel()
        vals = tv[coo.col]
        msk = vals > 0
        mad_sum = np.bincount(coo.row[msk], weights=np.abs(coo.data[msk] - vals[msk]), minlength=m)
        frames.append(pd.DataFrame({
            "target_idx": np.int32(t), "target_user_id": user_ids[t],
            "cand_idx": cand.astype(np.int32), "cand_user_id": user_ids[cand],
            "n_target": np.int32(n_rated[t]), "n_cand": n_rated[cand].astype(np.int32),
            "overlap": o.astype(np.int32),
            "cosine_common": cos_common, "cosine_full": cos_full,
            "jaccard": jac, "overlap_coef": coef, "mad_common": mad_sum[cand] / o,
        }))
        print(f"  [pairs] target {j + 1}/{len(target_rows)} (idx {t}): {len(cand)} candidates")
    out = pd.concat(frames, ignore_index=True)
    if groups:
        out.insert(2, "activity_group", pd.Categorical(out["target_idx"].map(groups)))
    return out


def pick_spread(df, n, sort_cols, ascending):
    """Deterministic top-n selection spread across targets (round-robin by within-target rank)."""
    d = df.sort_values(sort_cols + ["target_idx", "cand_idx"], ascending=ascending + [True, True],
                       kind="mergesort").copy()
    d["_rk"] = d.groupby("target_idx").cumcount()
    d = d.sort_values("_rk", kind="mergesort").head(n).drop(columns="_rk")
    return d


def progressive_cosine(R, a, b):
    """Running cosine_common as co-rated items are added in ascending item-index order (Q1.6)."""
    ra, rb = R.getrow(a), R.getrow(b)
    common, pa, pb = np.intersect1d(ra.indices, rb.indices, assume_unique=True, return_indices=True)
    x, y = ra.data[pa], rb.data[pb]
    cos = np.cumsum(x * y) / np.sqrt(np.cumsum(x * x) * np.cumsum(y * y))
    return common, x, y, cos


def cosine_of(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(x @ y / np.sqrt((x @ x) * (y @ y)))


# ==============================================================================================
# 3. TASK ANALYSES
# ==============================================================================================
def per_target_summary(df, R):
    n_rated = np.diff(R.indptr)
    rows = []
    for t, g in df.groupby("target_idx"):
        o = g["overlap"].to_numpy()
        rows.append({"target_idx": int(t), "target_user_id": int(g["target_user_id"].iloc[0]),
                     "activity_group": (g["activity_group"].iloc[0] if "activity_group" in g else ""),
                     "n_train_ratings": int(n_rated[t]), "n_candidates_overlap_ge1": len(g),
                     "mean_overlap": o.mean(), "median_overlap": float(np.median(o)), "max_overlap": int(o.max()),
                     "pct_overlap_eq1": 100 * (o == 1).mean(), "pct_overlap_lt5": 100 * (o < 5).mean(),
                     "pct_overlap_lt10": 100 * (o < 10).mean(), "pct_overlap_ge30": 100 * (o >= 30).mean()})
    return pd.DataFrame(rows)


def cosine_jaccard_relationship(df):
    """T6: Spearman correlation + quadrant table. Thresholds are recorded, not hidden."""
    pc = COSINE_PRIMARY
    j_thr = float(df["jaccard"].quantile(HIGH_JACCARD_QUANTILE))
    hc, hj = df[pc] >= HIGH_COSINE, df["jaccard"] >= j_thr
    quad = pd.DataFrame({
        "quadrant": ["high cos & high Jaccard", "high cos & low Jaccard",
                     "low cos & high Jaccard", "low cos & low Jaccard"],
        "pairs": [int((hc & hj).sum()), int((hc & ~hj).sum()), int((~hc & hj).sum()), int((~hc & ~hj).sum())]})
    quad["share_pct"] = 100 * quad["pairs"] / len(df)
    info = {"cosine_column": pc, "high_cosine_threshold": HIGH_COSINE,
            "high_jaccard_threshold": j_thr, "high_jaccard_quantile": HIGH_JACCARD_QUANTILE,
            "spearman_cosine_vs_jaccard": float(df[[pc, "jaccard"]].corr(method="spearman").iloc[0, 1]),
            "spearman_cosine_vs_overlap": float(df[[pc, "overlap"]].corr(method="spearman").iloc[0, 1]),
            "spearman_jaccard_vs_overlap": float(df[["jaccard", "overlap"]].corr(method="spearman").iloc[0, 1]),
            "p_high_jaccard_given_high_cosine": float(hj[hc].mean()) if hc.any() else float("nan"),
            "p_high_cosine_given_high_jaccard": float(hc[hj].mean()) if hj.any() else float("nan")}
    return info, quad, j_thr


def binned_cosine_by_overlap(df):
    pc = COSINE_PRIMARY
    cut = pd.cut(df["overlap"], bins=OVERLAP_BINS, right=False)
    g = df.groupby(cut, observed=True)
    out = g[pc].agg(pairs="size", mean_cosine="mean", median_cosine="median",
                    q25=lambda s: s.quantile(.25), q75=lambda s: s.quantile(.75))
    out["share_cos_ge_high_pct"] = g[pc].apply(lambda s: 100 * (s >= HIGH_COSINE).mean())
    out["mean_mad_common"] = g["mad_common"].mean()
    out["mean_jaccard"] = g["jaccard"].mean()
    out.index = out.index.astype(str)
    return out.reset_index().rename(columns={"overlap": "overlap_bin", "index": "overlap_bin"})


def question_1_5(df):
    """Q1.5: per target compare best-cosine 3-overlap candidate vs best-cosine >=30-overlap candidate."""
    pc = COSINE_PRIMARY
    A = df[df["overlap"] == 3].sort_values([pc, "mad_common", "cand_idx"], ascending=[False, True, True])
    B = df[df["overlap"] >= HIGH_OVERLAP_MIN].sort_values([pc, "cand_idx"], ascending=[False, True])
    a_best, b_best = A.groupby("target_idx").head(1).set_index("target_idx"), \
        B.groupby("target_idx").head(1).set_index("target_idx")
    both = a_best.index.intersection(b_best.index)
    rows = []
    for t in both:
        a, b = a_best.loc[t], b_best.loc[t]
        rows.append({"target_idx": int(t), "A_cand_idx": int(a.cand_idx), "A_overlap": 3,
                     "A_cosine": a[pc], "A_mad": a.mad_common, "A_jaccard": a.jaccard,
                     "B_cand_idx": int(b.cand_idx), "B_overlap": int(b.overlap),
                     "B_cosine": b[pc], "B_mad": b.mad_common, "B_jaccard": b.jaccard,
                     "A_more_similar": bool(a[pc] >= b[pc]), "A_less_disagreement": bool(a.mad_common < b.mad_common)})
    return pd.DataFrame(rows)


def build_outputs(ctx, out_dir, crosscheck=True):
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    R, user_ids, targets = ctx["train"], ctx["user_ids"], np.asarray(ctx["target_rows"])
    pc = COSINE_PRIMARY
    notes = []

    # ---- T1 ------------------------------------------------------------------------------
    print("[T1] computing co-rating statistics for all target/candidate pairs ...")
    df = compute_pair_table(R, user_ids, targets, ctx.get("target_groups"))
    check = crosscheck_with_shared_engine(R, targets, df) if crosscheck else None
    big = out_dir / "corating_all_pairs.csv.gz"
    df.round(6).to_csv(big, index=False, compression={"method": "gzip", "mtime": 0})
    if big.stat().st_size > 90 * 1024 ** 2:
        notes.append(f"{big.name} is {big.stat().st_size / 1024 ** 2:.0f} MB: do NOT git add it (GitHub limit 100 MB).")
    summ = per_target_summary(df, sp.csr_matrix(R))
    summ.round(4).to_csv(out_dir / "corating_per_target_summary.csv", index=False)
    overall = {"n_targets": int(len(targets)), "n_pairs_overlap_ge1": int(len(df)),
               "overlap_quantiles": {str(q): float(df["overlap"].quantile(q)) for q in (.5, .75, .9, .99)},
               "share_overlap_eq1_pct": float(100 * (df.overlap == 1).mean()),
               "share_overlap_lt5_pct": float(100 * (df.overlap < 5).mean()),
               "share_overlap_ge30_pct": float(100 * (df.overlap >= HIGH_OVERLAP_MIN).mean()),
               "share_cos_ge_high_pct": float(100 * (df[pc] >= HIGH_COSINE).mean()),
               "share_cos_ge_high_among_overlap_eq1_pct": float(100 * (df.loc[df.overlap == 1, pc] >= HIGH_COSINE).mean()),
               "share_cos_ge_high_among_overlap_ge30_pct": float(100 * (df.loc[df.overlap >= HIGH_OVERLAP_MIN, pc] >= HIGH_COSINE).mean()),
               "share_overlap_ge_beta_pct": {str(b): float(100 * (df.overlap >= b).mean()) for b in BETAS_DIAGNOSTIC},
               "mean_cosine_overlap_lt5": float(df.loc[df.overlap < 5, pc].mean()),
               "mean_cosine_overlap_ge30": float(df.loc[df.overlap >= HIGH_OVERLAP_MIN, pc].mean()),
               "cosine_common_vs_full_spearman": float(df[["cosine_common", "cosine_full"]].corr(method="spearman").iloc[0, 1])}

    # ---- T2 / T3 / T4 --------------------------------------------------------------------
    low_pool = df[(df.overlap >= LOW_OVERLAP_MIN) & (df.overlap <= LOW_OVERLAP_MAX) & (df[pc] >= HIGH_COSINE)]
    low = pick_spread(low_pool, N_LOW_PAIRS, [pc, "overlap"], [False, True])
    if len(low) < 5:
        notes.append(f"Only {len(low)} low-overlap/high-cosine pairs found; thresholds must be relaxed and justified.")
    high = pick_spread(df[df.overlap >= HIGH_OVERLAP_MIN], N_HIGH_PAIRS, ["overlap"], [False])
    if len(high) < 5:
        notes.append(f"Only {len(high)} high-overlap pairs found.")
    low.assign(group="low_overlap_high_cosine").round(6).to_csv(out_dir / "T2_low_overlap_high_cosine_pairs.csv", index=False)
    high.assign(group="high_overlap").round(6).to_csv(out_dir / "T3_high_overlap_pairs.csv", index=False)
    sel = pd.concat([low.assign(group="low_overlap_high_cosine"), high.assign(group="high_overlap")])
    sel[["group", "activity_group", "target_idx", "target_user_id", "cand_idx", "cand_user_id", "n_target", "n_cand",
         "overlap", pc, "jaccard", "overlap_coef", "mad_common"]].round(6).to_csv(
        out_dir / "T4_selected_pairs_jaccard.csv", index=False)

    # ---- T6 ------------------------------------------------------------------------------
    rel, quad, j_thr = cosine_jaccard_relationship(df)
    quad.round(4).to_csv(out_dir / "T6_cosine_jaccard_quadrants.csv", index=False)
    (out_dir / "T6_cosine_jaccard_relationship.json").write_text(json.dumps(rel, indent=2))
    binned = binned_cosine_by_overlap(df)
    binned.round(6).to_csv(out_dir / "binned_cosine_by_overlap.csv", index=False)

    # ---- T7 ------------------------------------------------------------------------------
    t7_pool = df[(df.overlap >= AGREE_MIN_OVERLAP) & (df.mad_common <= AGREE_MAD_MAX) & (df.overlap_coef <= REL_OVERLAP_MAX)]
    t7 = pick_spread(t7_pool, 10, ["overlap_coef", "mad_common"], [True, True])
    t7.round(6).to_csv(out_dir / "T7_high_agreement_low_relative_overlap.csv", index=False)
    overall["T7_pool_size"] = int(len(t7_pool))

    # ---- Q1.4 ----------------------------------------------------------------------------
    one = df[(df.overlap >= 2) & (df[pc] >= 1 - 1e-9)].sort_values(["jaccard", "cand_idx"]).head(1)
    q14_math = {"n_items_each": 100, "overlap": 2, "ratings_A": [4, 4], "ratings_B": [4, 4]}
    q14_math["cosine"] = cosine_of([4, 4], [4, 4])
    q14_math["jaccard"] = 2 / (100 + 100 - 2)

    # ---- Q1.5 ----------------------------------------------------------------------------
    q15 = question_1_5(df)
    q15.round(6).to_csv(out_dir / "Q1_5_three_vs_thirty_comparison.csv", index=False)

    # ---- Q1.6 : progressive cosine -------------------------------------------------------
    rng = np.random.default_rng(SEED)
    pool = df[df.overlap >= HIGH_OVERLAP_MIN]
    samp = pool.iloc[rng.choice(len(pool), size=min(1500, len(pool)), replace=False)] if len(pool) else pool
    best = None
    for r in samp.itertuples():
        _, _, _, cs = progressive_cosine(R, int(r.target_idx), int(r.cand_idx))
        drop = float(cs[:max(2, HIGH_OVERLAP_MIN // 3)].max() - cs[-1])
        if best is None or drop > best[0]:
            best = (drop, r, cs)
    q16 = None
    if best is not None:
        drop, r, cs = best
        ks = sorted({1, 2, 3, 5, 10, 20, len(cs)} & set(range(1, len(cs) + 1)))
        q16 = {"target_idx": int(r.target_idx), "cand_idx": int(r.cand_idx), "final_overlap": int(len(cs)),
               "cosine_at_k": {int(k): float(cs[k - 1]) for k in ks}, "drop_from_early_max": drop}
        pd.DataFrame({"k_corated_items": np.arange(1, len(cs) + 1), "running_cosine": cs}).round(6).to_csv(
            out_dir / "Q1_6_progressive_cosine.csv", index=False)
    toy_q16 = {"A": [5, 5, 1], "B": [5, 5, 5], "cos_first2": cosine_of([5, 5], [5, 5]),
               "cos_all3": cosine_of([5, 5, 1], [5, 5, 5])}

    # ---- Counterexamples (five) ----------------------------------------------------------
    INT_KEYS = ("target_idx", "target_user_id", "cand_idx", "cand_user_id", "n_target", "n_cand", "overlap")
    FLOAT_KEYS = ("cosine_common", "cosine_full", "jaccard", "overlap_coef", "mad_common")

    def rec(row):
        return {**{k: int(row[k]) for k in INT_KEYS}, **{k: float(row[k]) for k in FLOAT_KEYS}}
    ces = []
    ces.append({"id": "CE1", "claim": "cosine = 1.0 can coexist with a very low Jaccard (Q1.4)",
                "evidence": rec(one.iloc[0]) if len(one) else None})
    if len(q15):
        cand = q15[q15.A_more_similar]
        pick = (cand if len(cand) else q15).assign(gap=lambda d: d.B_mad - d.A_mad).sort_values("gap", ascending=False).head(1)
        ces.append({"id": "CE2", "claim": "a candidate with only 3 co-ratings can beat (higher cosine, lower MAD) a candidate with >=30 "
                    "co-ratings, so overlap size alone cannot decide the preferred neighbour; yet 3 ratings are fragile evidence (Q1.5)", "evidence": pick.iloc[0].to_dict()})
    else:
        ces.append({"id": "CE2", "claim": "Q1.5", "evidence": None})
    ces.append({"id": "CE3", "claim": "adding co-rated items can LOWER cosine (Q1.6)",
                "evidence": q16, "toy_example": toy_q16})
    blind = df[(df.overlap >= AGREE_MIN_OVERLAP) & (df[pc] >= HIGH_COSINE)].sort_values(
        ["mad_common", "overlap"], ascending=[False, False]).head(1)
    ces.append({"id": "CE4", "claim": "high raw cosine with large rating disagreement (cosine ignores rating level)",
                "evidence": rec(blind.iloc[0]) if len(blind) else None})
    hj_lc = df[(df.jaccard >= j_thr) & (df[pc] <= df[pc].quantile(0.05))].sort_values("jaccard", ascending=False).head(1)
    ces.append({"id": "CE5", "claim": "high Jaccard without high cosine (T6): large shared item set, different tastes",
                "evidence": rec(hj_lc.iloc[0]) if len(hj_lc) else None})
    (out_dir / "five_counterexamples.json").write_text(json.dumps(ces, indent=2, default=float))

    # ---- Plots ---------------------------------------------------------------------------
    make_plots(df, sel, binned, q16 and best[2], j_thr, out_dir)

    # ---- Narrative files with computed numbers -------------------------------------------
    write_qa(out_dir, q14_math, one, q15, q16, toy_q16, overall, rel)
    write_diagnostic(out_dir, overall, rel, binned)

    meta = {"seed": SEED, "cosine_primary": COSINE_PRIMARY, "high_cosine": HIGH_COSINE,
            "low_overlap_range": [LOW_OVERLAP_MIN, LOW_OVERLAP_MAX], "high_overlap_min": HIGH_OVERLAP_MIN,
            "high_jaccard_quantile": HIGH_JACCARD_QUANTILE, "agreement_mad_max": AGREE_MAD_MAX,
            "relative_overlap_max": REL_OVERLAP_MAX, "data_used": "TRAINING ratings only",
            "targets": [int(t) for t in targets], "crosscheck_vs_shared_engine": check,
            "split_report": ctx.get("split_report"), "overall": overall, "warnings": notes,
            "runtime_seconds": round(time.time() - t0, 2)}
    (out_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2, default=float))
    print(f"[done] outputs in {out_dir}  ({meta['runtime_seconds']} s)")
    for n in notes:
        print("[warning]", n)
    return df


# ==============================================================================================
# 4. PLOTS (titles, labelled axes; interpretations are written in the report from these numbers)
# ==============================================================================================
def make_plots(df, sel, binned, prog_cos, j_thr, out_dir):
    pc = COSINE_PRIMARY
    rng = np.random.default_rng(SEED)
    d = df if len(df) <= 250_000 else df.iloc[rng.choice(len(df), 250_000, replace=False)]
    low_m, high_m = d.overlap <= LOW_OVERLAP_MAX, d.overlap >= HIGH_OVERLAP_MIN
    mid_m = ~(low_m | high_m)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(d.overlap[mid_m], d[pc][mid_m], s=4, c="lightgrey", alpha=.4, label="medium overlap", rasterized=True)
    ax.scatter(d.overlap[low_m], d[pc][low_m], s=5, c="tab:red", alpha=.35, label=f"low overlap (<= {LOW_OVERLAP_MAX})", rasterized=True)
    ax.scatter(d.overlap[high_m], d[pc][high_m], s=5, c="tab:blue", alpha=.5, label=f"high overlap (>= {HIGH_OVERLAP_MIN})", rasterized=True)
    for g, mk, col in (("low_overlap_high_cosine", "*", "darkred"), ("high_overlap", "D", "navy")):
        s = sel[sel.group == g]
        ax.scatter(s.overlap, s[pc], s=90, marker=mk, c=col, edgecolors="black", zorder=5, label=f"selected: {g}")
    ax.axhline(HIGH_COSINE, ls="--", c="k", lw=.8)
    ax.set_xscale("log"); ax.set_xlabel("Number of co-rated items (log scale)")
    ax.set_ylabel("Raw cosine similarity (co-rated items)")
    ax.set_title("Raw cosine similarity vs co-rating overlap (target users x all candidates)")
    ax.legend(loc="lower right", fontsize=8); fig.tight_layout()
    fig.savefig(out_dir / "T5_cosine_vs_overlap_scatter.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(d.jaccard, d[pc], s=4, c="tab:purple", alpha=.25, rasterized=True)
    ax.axhline(HIGH_COSINE, ls="--", c="k", lw=.8); ax.axvline(j_thr, ls="--", c="k", lw=.8)
    ax.set_xscale("log"); ax.set_xlabel("Jaccard similarity of rated-item sets (log scale)")
    ax.set_ylabel("Raw cosine similarity (co-rated items)")
    ax.set_title("Cosine vs Jaccard: dashed lines = 'high' thresholds")
    fig.tight_layout(); fig.savefig(out_dir / "T6_cosine_vs_jaccard_scatter.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(binned))
    ax.plot(x, binned["mean_cosine"], "o-", label="mean"); ax.plot(x, binned["median_cosine"], "s--", label="median")
    ax.fill_between(x, binned["q25"], binned["q75"], alpha=.2, label="IQR")
    ax.set_xticks(x); ax.set_xticklabels(binned["overlap_bin"], rotation=30, fontsize=8)
    ax.set_xlabel("Overlap bin (number of co-rated items)"); ax.set_ylabel("Raw cosine similarity")
    ax.set_title("Does more co-rating evidence raise cosine? (binned)")
    ax.legend(); fig.tight_layout(); fig.savefig(out_dir / "Q1_6_binned_cosine_by_overlap.png", dpi=150); plt.close(fig)

    if prog_cos is not None:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(np.arange(1, len(prog_cos) + 1), prog_cos, "o-")
        ax.set_xlabel("Number of co-rated items included (ascending item index)")
        ax.set_ylabel("Running raw cosine")
        ax.set_title("Q1.6 counterexample: cosine falls as co-rated items are added")
        fig.tight_layout(); fig.savefig(out_dir / "Q1_6_progressive_cosine.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(np.log10(df.overlap), bins=60, color="tab:green")
    ax.set_yscale("log"); ax.set_xlabel("log10(number of co-rated items)"); ax.set_ylabel("Number of pairs (log scale)")
    ax.set_title("Distribution of co-rating overlap between targets and candidates")
    fig.tight_layout(); fig.savefig(out_dir / "T1_overlap_distribution.png", dpi=150); plt.close(fig)


# ==============================================================================================
# 5. NARRATIVE OUTPUTS (numbers come from the run; no invented results)
# ==============================================================================================
def write_qa(out_dir, q14, one, q15, q16, toy16, overall, rel):
    L = ["# Q1.4 - Q1.6 (generated from the executed run)\n"]
    L.append("## Q1.4  Can cosine = 1.0 coexist with a very low Jaccard?\n")
    L.append("**Yes.** For the co-rated-item cosine, cos = 1 iff the two users' ratings on C = I_a & I_b are positively "
             "proportional. Jaccard = |C| / (|I_a| + |I_b| - |C|) ignores the ratings and depends only on set sizes.\n")
    L.append(f"Construction: both users rate {q14['n_items_each']} items, sharing {q14['overlap']} of them with ratings "
             f"{q14['ratings_A']} and {q14['ratings_B']}: cosine = {q14['cosine']:.4f}, "
             f"Jaccard = 2/(100+100-2) = {q14['jaccard']:.4f}. For |I_a| = |I_b| = n, Jaccard = 2/(2n-2) -> 0 as n grows "
             "while cosine stays 1.\n")
    L.append("Convention note: if missing ratings were zero-filled into full vectors (cosine_full over the union), "
             "cos = 1 would force identical supports and hence Jaccard = 1; the project rule that missing != 0 is "
             "exactly what makes the dissociation possible.\n")
    if len(one):
        r = one.iloc[0]
        L.append(f"Observed in the data: target idx {int(r.target_idx)} vs candidate idx {int(r.cand_idx)}: overlap {int(r.overlap)}, "
                 f"cosine {r.cosine_common:.6f}, Jaccard {r.jaccard:.6f}.\n")
    L.append("## Q1.5  3 co-ratings vs 30 co-ratings: must B always be preferred?\n")
    L.append("**No - and A must not be preferred automatically either.** The overlap measures the *amount* of evidence, "
             "the cosine measures *agreement within* that evidence; neither implies the other.\n")
    if len(q15):
        L.append(f"Across {len(q15)} targets having both candidate types: the best-cosine 3-overlap candidate has cosine >= the best "
                 f"30+-overlap candidate in {100 * q15.A_more_similar.mean():.1f}% of targets, and lower rating disagreement (MAD) in "
                 f"{100 * q15.A_less_disagreement.mean():.1f}% of targets. See Q1_5_three_vs_thirty_comparison.csv and CE2.\n")
    L.append("Caution (selection effect): taking the BEST of thousands of 3-overlap candidates almost guarantees a near-perfect "
             "cosine by chance, so A looking better does not prove A is the better neighbour; this is exactly why small-overlap "
             "similarity is unreliable. Judge it on held-out prediction error (Section 2), not on the similarity score.\n")
    L.append("Implication: a 3-co-rating similarity is statistically fragile (one rating changes it), a 30-co-rating similarity is "
             "stable but may be genuinely lower; significance weighting (Section 2) is the principled compromise.\n")
    L.append("## Q1.6  Does more co-rated items necessarily increase cosine?\n")
    L.append("**No.** Cosine measures direction agreement, not amount of evidence. "
             f"Toy counterexample: A={toy16['A']}, B={toy16['B']}: cosine on the first two co-rated items = {toy16['cos_first2']:.4f}; "
             f"after adding the third = {toy16['cos_all3']:.4f}.\n")
    if q16:
        L.append(f"Data counterexample (target idx {q16['target_idx']}, candidate idx {q16['cand_idx']}): running cosine at "
                 f"k co-rated items = {q16['cosine_at_k']} (drop of {q16['drop_from_early_max']:.4f} from early maximum). "
                 f"Population level: Spearman(cosine, overlap) = {rel['spearman_cosine_vs_overlap']:.4f}"
                 + (" (negative: across all pairs, more co-rated items go with LOWER cosine on average)"
                    if rel['spearman_cosine_vs_overlap'] < 0 else "")
                 + "; see binned_cosine_by_overlap.csv.\n")
    (out_dir / "Q1_4_to_Q1_6_answers.md").write_text("\n".join(L), encoding="utf-8")


def write_diagnostic(out_dir, overall, rel, binned):
    q = overall["overlap_quantiles"]
    ge = overall["share_overlap_ge_beta_pct"]
    L = ["# Short diagnostic conclusion (numbers generated by the run)\n",
         "## Co-rating evidence",
         f"- Median overlap between a target and a candidate is {q['0.5']:.0f} items (75th pct {q['0.75']:.0f}, 90th pct {q['0.9']:.0f}, "
         f"99th pct {q['0.99']:.0f}). {overall['share_overlap_lt5_pct']:.1f}% of pairs share fewer than 5 items "
         f"({overall['share_overlap_eq1_pct']:.1f}% share exactly one); only {overall['share_overlap_ge30_pct']:.2f}% share >= {HIGH_OVERLAP_MIN}.",
         f"- {overall['share_cos_ge_high_pct']:.2f}% of all pairs have raw cosine >= {HIGH_COSINE}; among single-overlap pairs "
         f"{overall['share_cos_ge_high_among_overlap_eq1_pct']:.1f}% (a one-item overlap gives cosine 1 by construction), among "
         f">= {HIGH_OVERLAP_MIN}-overlap pairs {overall['share_cos_ge_high_among_overlap_ge30_pct']:.2f}%.",
         f"- Mean raw cosine: {overall['mean_cosine_overlap_lt5']:.4f} for pairs with < 5 co-rated items vs "
         f"{overall['mean_cosine_overlap_ge30']:.4f} for pairs with >= {HIGH_OVERLAP_MIN}.",
         "\n## Cosine vs Jaccard",
         f"- Spearman(cosine, Jaccard) = {rel['spearman_cosine_vs_jaccard']:.3f}; P(high Jaccard | high cosine) = "
         f"{rel['p_high_jaccard_given_high_cosine']:.3f}; P(high cosine | high Jaccard) = {rel['p_high_cosine_given_high_jaccard']:.3f}."]
    if rel["spearman_cosine_vs_overlap"] < 0 < rel["spearman_jaccard_vs_overlap"]:
        L.append(f"- Overlap pulls the two measures in opposite directions: Spearman(cosine, overlap) = "
                 f"{rel['spearman_cosine_vs_overlap']:.3f} while Spearman(Jaccard, overlap) = {rel['spearman_jaccard_vs_overlap']:.3f}. "
                 "This is the mechanism behind high cosine and high Jaccard rarely occurring together.")
    else:
        L.append(f"- Spearman(cosine, overlap) = {rel['spearman_cosine_vs_overlap']:.3f}, Spearman(Jaccard, overlap) = "
                 f"{rel['spearman_jaccard_vs_overlap']:.3f}.")
    L += ["\n## Dataset characteristics likely to affect later experiments (Section 2 and 3)",
          "- Share of target-candidate pairs whose overlap reaches each candidate beta (pairs below beta would be down-weighted by "
          "min(overlap, beta)/beta): " + ", ".join(f"beta={b}: {ge[str(b)]:.1f}%" for b in BETAS_DIAGNOSTIC) + ".",
          f"- Therefore: with beta={BETAS_DIAGNOSTIC[-1]}, {100 - ge[str(BETAS_DIAGNOSTIC[-1])]:.1f}% of target-candidate pairs fall below the "
          "threshold and are down-weighted, so a large beta can shrink the set of usable neighbours and prediction coverage "
          "(to be measured in Section 2); raw cosine alone is dominated by tiny overlaps."]
    if overall["mean_cosine_overlap_lt5"] > overall["mean_cosine_overlap_ge30"]:
        L.append("- Small-overlap cosine is inflated on average relative to large-overlap cosine in this dataset.")
    else:
        L.append("- In this dataset small-overlap cosine is NOT higher on average than large-overlap cosine; the risk is instability "
                 "and extreme values, not a systematic upward bias.")
    (out_dir / "diagnostic_conclusion.md").write_text("\n".join(L), encoding="utf-8")


# ==============================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true", help="run on synthetic data into a temp folder")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--skip-crosscheck", action="store_true", help="skip the comparison with utils.similarity")
    args = ap.parse_args()
    if args.selftest:
        out = args.out_dir or Path(tempfile.mkdtemp(prefix="s1p2_selftest_"))
        try:
            build_outputs(make_synthetic_context(), out, crosscheck=not args.skip_crosscheck)
        except ImportError:
            print("[selftest] utils not importable here; running without the shared-engine crosscheck")
            build_outputs(make_synthetic_context(), out, crosscheck=False)
        return
    build_outputs(load_shared_context(), args.out_dir or DEFAULT_OUT_DIR, crosscheck=not args.skip_crosscheck)


if __name__ == "__main__":
    main()
