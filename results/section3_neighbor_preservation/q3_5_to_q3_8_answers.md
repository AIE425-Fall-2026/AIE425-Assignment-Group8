# Section 3 Part 2 - Q3.5 to Q3.8 (generated from the executed run)

Setting: mean-centered cosine, beta=40, K-means K=15, NP@10 over the top-10 global neighbours of the 30 target users.

## Q3.5 Can two users in different clusters be more similar than two users in the same cluster?

**Yes.** K-means groups users by only three summary features (mean rating, log rating count, rating standard deviation) and never looks at WHICH items were rated, whereas the similarity does. Two users can therefore share many similar ratings yet fall in different clusters.

In this data: for 30 of 30 targets at least one out-of-cluster user is more similar to the target than its 10th most similar in-cluster neighbour, and for 27 targets the single most similar user lies outside the target's cluster (`q35_cross_cluster_similarity.csv`). Average NP@10 is 0.073, so on average 92.7% of the global top-10 neighbours are in other clusters.

## Q3.6 If clustering removes 80% of candidate neighbours but preserves only 40% of the top-10, is that necessarily a good trade-off?

**No.** Preservation alone does not decide it; accuracy, coverage and cost must be weighed together. Here, K=15 keeps on average 7.78% of the candidates per target and preserves 7.3% of the top-10 neighbours (NP@10 = 0.073). A random assignment of users to clusters would be expected to preserve only about 7.78%, so the clustering preserves no more neighbours than a random assignment would (lift 0.94x).

Whether lost neighbours matter for accuracy is measured in Task 7: Spearman(NP@10, MAE change strict - global on common pairs) = -0.225 (n = 30, p = 0.232). 18 of the 30 targets have NP@10 = 0, so this correlation rests mainly on the remaining 12 targets with some preservation. The correlation is not statistically distinguishable from zero in this sample of 30 targets. A trade-off is good only if the measured MAE/RMSE and coverage are acceptable for the saved computation savings.

## Q3.7 Does restoring the excluded neighbours always improve prediction accuracy?

**No.** More neighbours add more rating evidence but also add less similar and out-of-cluster users that can add noise.

Evidence from the existing boundary-relaxation test (read-only): on the 930 pairs predicted by both strict and relaxed CF, the relaxed neighbourhood was better for 38.7% of pairs and worse for 39.7%; per user it was better for 14 and worse for 16 of 30 users. Common-pair MAE: strict 0.7306 vs relaxed 0.7237; coverage: strict 85.40% vs relaxed 86.50%.

## Q3.8 How does the number of clusters affect the probability of excluding useful neighbours?

Average NP@10 goes from 0.267 at K=5 to 0.010 at K=50; the probability that a top-10 neighbour is excluded therefore rises from 0.733 to 0.990. NP@10 does not decrease strictly monotonically with K in this run (K-means solutions for different K are separate fits). More clusters mean smaller clusters, so a fixed neighbour is more likely to fall in another cluster; the share of candidates kept falls from 21.82% to 2.23%. Compared with a random assignment (which would preserve the same share as the share of candidates kept), the lift of NP@10 is 1.22x at K=5 and 0.45x at K=50 (range 0.45x to 1.26x; below 1x means worse than chance); see `np_vs_number_of_clusters.csv`.

## Verification

Re-derived global and strict predictions vs the group's saved Part-1 predictions: PASSED (tolerance 1e-09).
