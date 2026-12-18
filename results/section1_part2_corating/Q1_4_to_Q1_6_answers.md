# Q1.4 - Q1.6 (generated from the executed run)

## Q1.4  Can cosine = 1.0 coexist with a very low Jaccard?

**Yes.** For the co-rated-item cosine, cos = 1 iff the two users' ratings on C = I_a & I_b are positively proportional. Jaccard = |C| / (|I_a| + |I_b| - |C|) ignores the ratings and depends only on set sizes.

Construction: both users rate 100 items, sharing 2 of them with ratings [4, 4] and [4, 4]: cosine = 1.0000, Jaccard = 2/(100+100-2) = 0.0101. For |I_a| = |I_b| = n, Jaccard = 2/(2n-2) -> 0 as n grows while cosine stays 1.

Convention note: if missing ratings were zero-filled into full vectors (cosine_full over the union), cos = 1 would force identical supports and hence Jaccard = 1; the project rule that missing != 0 is exactly what makes the dissociation possible.

Observed in the data: target idx 11495 vs candidate idx 16245: overlap 2, cosine 1.000000, Jaccard 0.001000.

## Q1.5  3 co-ratings vs 30 co-ratings: must B always be preferred?

**No - and A must not be preferred automatically either.** The overlap measures the *amount* of evidence, the cosine measures *agreement within* that evidence; neither implies the other.

Across 28 targets having both candidate types: the best-cosine 3-overlap candidate has cosine >= the best 30+-overlap candidate in 100.0% of targets, and lower rating disagreement (MAD) in 100.0% of targets. See Q1_5_three_vs_thirty_comparison.csv and CE2.

Caution (selection effect): taking the BEST of thousands of 3-overlap candidates almost guarantees a near-perfect cosine by chance, so A looking better does not prove A is the better neighbour; this is exactly why small-overlap similarity is unreliable. Judge it on held-out prediction error (Section 2), not on the similarity score.

Implication: a 3-co-rating similarity is statistically fragile (one rating changes it), a 30-co-rating similarity is stable but may be genuinely lower; significance weighting (Section 2) is the principled compromise.

## Q1.6  Does more co-rated items necessarily increase cosine?

**No.** Cosine measures direction agreement, not amount of evidence. Toy counterexample: A=[5, 5, 1], B=[5, 5, 5]: cosine on the first two co-rated items = 1.0000; after adding the third = 0.8893.

Data counterexample (target idx 61167, candidate idx 44295): running cosine at k co-rated items = {1: 1.0, 2: 0.8574929257125441, 3: 0.35007002100700246, 5: 0.7001095368164211, 10: 0.5609367484406524, 20: 0.6879592648866708, 38: 0.6356119077308351} (drop of 0.3644 from early maximum). Population level: Spearman(cosine, overlap) = -0.4742 (negative: across all pairs, more co-rated items go with LOWER cosine on average); see binned_cosine_by_overlap.csv.
