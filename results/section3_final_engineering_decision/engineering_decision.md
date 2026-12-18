# Section 3 Part 4 — Final Engineering Decision

## Four-configuration comparison

See `four_configuration_comparison.csv` for accuracy, coverage, similarity comparisons, measured runtime, and memory estimates.

## Recommendation under the stated rule

**Boundary-relaxed clustering-based user CF**.

Rule: Lowest MAE among methods within 1.0 percentage point of the highest coverage; tie-break lower similarity build+compute time, then lower RMSE.

This is a dataset- and requirement-dependent recommendation, not a universal ranking. The computationally cheapest model is not automatically the best engineering choice.

## Scope and limitations

- Item-based full-target TEST results use beta, k, and minimum-overlap selected on the 20-item validation case study; this choice is explicit and must be discussed.
- Dense-memory values are theoretical estimates, not measured peak process RAM.
- Item-based similarity comparisons count target-item-to-candidate-item pairs and are not semantically identical to user-user comparisons.
- Runtime values are hardware-dependent and should be rerun on the submission machine for final reporting.
