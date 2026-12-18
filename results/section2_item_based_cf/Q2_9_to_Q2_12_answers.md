# Section 2 Part 2 — Analytical Questions (Q2.9–Q2.12)


**Q2.9 Why is user-mean centering appropriate when calculating adjusted cosine similarity between items?**

Adjusted cosine subtracts each user's training-set mean before comparing item rating vectors. This reduces user-scale bias (some users systematically rate high or low) and makes the similarity reflect whether the same users rate both items above or below their own baselines.

**Q2.10 Can two items have strongly positive adjusted cosine similarity even when their average ratings are substantially different?**

Yes. Adjusted cosine measures co-variation of user-centered deviations, not similarity of raw item means. Two items can have different average ratings but still receive above- or below-usual ratings from the same users, producing positive adjusted cosine.

**Q2.11 Why might item-based CF provide more stable recommendations while still producing inaccurate predictions for particular users?**

Item-item relationships can be reused across users and are not rebuilt from each target user's nearest-neighbor ranking, which can improve recommendation-list stability. However, a particular user may have rated too few of the target item's similar items, or their preferences may differ from the population-level item relationship. The saved `item_neighbor_stability_by_target.csv` and `prediction_difference_cases.csv` provide dataset-specific evidence.

**Q2.12 If item-based CF achieves lower MAE but substantially lower coverage than user-based CF, can it automatically be considered better?**

No. MAE is conditional on successful predictions, while coverage measures the fraction of requested pairs that receive predictions. A lower MAE with substantially lower coverage may reflect selective prediction on easier pairs. Compare both methods on their common successfully predicted pairs as well as reporting overall coverage. In this run, the common-pair MAEs are item-based=0.5890 and user-based=0.6125; the full metrics are in `paired_test_comparison.csv`.

## Selected configuration

- beta=5
- neighborhood size k=5
- minimum common raters=1
- Validation selection criterion: lowest validation MAE; tie-break higher coverage.

