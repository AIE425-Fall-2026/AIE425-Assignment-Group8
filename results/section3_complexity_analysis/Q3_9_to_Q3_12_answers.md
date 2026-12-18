# Section 3 Part 3 — Computational Complexity Challenge

## Theoretical comparison counts

For m=69,878 active users and K=15 clusters:

- Global comparisons: C_global = m(m-1)/2 = **2,441,432,503**.
- Strict within-cluster comparisons: C_cluster = sum(m_c(m_c-1)/2) = **184,818,207**.
- Theoretical pair-count reduction: **92.43%** (factor 13.21x).

## Dense float64 memory estimates

- Global dense matrix: **36.38 GiB**.
- Sum of strict within-cluster dense matrices: **2.75 GiB**.
- Estimated dense-storage reduction: **92.43%**.

These are theoretical storage estimates (8 bytes per float64 entry), not measured peak RAM.

## Measured TEST comparison at K=15

| Configuration | MAE | RMSE | Coverage | Measured comparisons | Similarity time (s) | Prediction time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Global | 0.7457 | 0.9581 | 85.95% | 2,096,310 | 1.5333 | 0.2067 |
| Strict | 0.7315 | 0.9613 | 85.40% | 163,142 | 0.3467 | 0.1630 |
| Boundary-relaxed | 0.7323 | 0.9646 | 86.50% | 635,433 | 1.3696 | 0.1546 |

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

- Theoretical all-user comparison counts are not the same as measured comparisons for the 30-target-user cohort.
- Dense-matrix memory estimates are not measured peak resident memory.
- Boundary-relaxed memory estimates the dense target-user-by-candidate-user blocks actually shaped by the saved experiment; sparse preprocessing structures are excluded.
- Runtime is hardware- and load-dependent.

