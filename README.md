# AIE425 Intelligent Recommender Systems — Group 8

**Course:** AIE425 — Intelligent Recommender Systems  
**Semester:** Fall 2026–2027  
**Assignment:** Neighborhood-Based Collaborative Filtering and Clustering-Based Collaborative Filtering Under Real-World Constraints  
**Group:** 8

## 1. Project overview

This project investigates the reliability, accuracy, and computational efficiency of neighborhood-based collaborative filtering under real-world data constraints.

The implementation is organized around the three assignment sections:

1. **Section One — Statistical Analysis and Rating Reliability**
   - Rating distribution and user behavior.
   - Co-rating evidence and similarity reliability.

2. **Section Two — Neighborhood-Based Collaborative Filtering**
   - User-based collaborative filtering.
   - Item-based collaborative filtering.
   - Similarity measures, significance weighting, neighborhood size, prediction accuracy, and coverage.

3. **Section Three — Clustering-Based CF and Computational Efficiency**
   - Clustering quality versus recommendation quality.
   - The missing-neighbor problem and boundary relaxation.
   - Computational complexity and final engineering decision.

The experiments use Python and shared project utilities for configuration, data loading, similarity computation, neighborhood construction, prediction, and evaluation.

## 2. Dataset

### MovieLens 10M

The project uses the **MovieLens 10M dataset** published by GroupLens Research at the University of Minnesota.

- Dataset information and download page: <https://grouplens.org/datasets/movielens/10m/>
- Dataset source: GroupLens Research, University of Minnesota.
- Dataset files used by the project:
  - `ratings.dat`
  - `movies.dat`
  - `tags.dat`

The original dataset documentation is included at `dataset/ml-10M100K/README.html`.

### Dataset statistics used in this project

The following values are taken from the project's generated `results/section1_statistical_analysis/dataset_statistics.json` and cleaning report.

| Property | Project value |
|---|---:|
| Users represented in the processed rating matrix | 69,878 |
| Items represented in the processed rating matrix | 10,677 |
| Observed ratings | 10,000,054 |
| Possible user-item pairs | 746,087,406 |
| Matrix density | 1.34% |
| Matrix sparsity | 98.66% |
| Global average rating | 3.51 |
| Minimum rating | 0.5 |
| Maximum rating | 5.0 |

The rating scale is numerical, from 0.5 to 5.0 in increments of 0.5.

### Data cleaning and duplicate handling

The shared configuration specifies the duplicate rule `keep_latest_timestamp`.

According to `results/dataset_cleaning_report.json`, the recorded cleaning run contains:

- Raw rows: 10,000,054
- Missing records removed: 0
- Out-of-range ratings removed: 0
- Off-grid ratings removed: 0
- Duplicate records removed: 0
- Clean rows: 10,000,054

The processed matrix statistics above describe the records represented in the project's analysis outputs. They should not be confused with the user and movie counts in the original dataset's general description.

### Download and placement instructions

1. Download the MovieLens 10M dataset from the GroupLens page linked above.
2. Extract the archive.
3. Place the dataset files in:

```text
dataset/
└── ml-10M100K/
    ├── ratings.dat
    ├── movies.dat
    ├── tags.dat
    └── README.html
```

4. Confirm that `ratings.dat` exists at `dataset/ml-10M100K/ratings.dat` before running the experiments.

**Dataset usage notice:** Follow the usage and attribution terms included in `dataset/ml-10M100K/README.html`. The original GroupLens documentation states that redistribution requires separate permission and that use of the dataset should be acknowledged in resulting publications.

## 3. Repository structure

```text
AIE425-Assignment-Group8/
│
├── dataset/
│   └── ml-10M100K/
│
├── results/
│   ├── cache/
│   ├── section1_statistical_analysis/
│   ├── section1_part2_corating/
│   ├── section2_user_based_cs1/
│   ├── section2_significance_weighting_cs2/
│   ├── section2_user_based_cs3/
│   ├── section2_item_based_cf/
│   ├── section3_kmeans/
│   ├── section3_k_sensitivity/
│   ├── section3_cluster_vs_global_cf/
│   ├── section3_neighbor_preservation/
│   ├── section3_boundary_relaxation/
│   ├── section3_complexity_analysis/
│   └── section3_final_engineering_decision/
│
├── section1_statistical_analysis/
├── section2_neighborhood_cf/
├── section3_clustering_cf/
├── utils/
├── requirements.txt
└── README.md
```

The repository may contain additional experiment-specific files and output directories. The tree above highlights the main components.

## 4. Environment and dependencies

The project is implemented in Python. The dependencies listed in `requirements.txt` are:

- NumPy
- pandas
- SciPy
- Matplotlib
- scikit-learn

### Setup on Windows

Run the following commands from the repository root in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If the virtual environment is already configured, activate it and install any missing dependencies.

## 5. Reproducibility and experimental protocol

The shared settings are defined in `utils/config.py`.

- Random seed: `425`
- Test fraction: `0.20`
- Validation fraction: `0.20` of the remaining non-test data
- Target users: 30 in total, with 10 users in each activity group (low, medium, and high)
- Minimum target training ratings: 20
- Minimum target test ratings: 10
- Rating scale: 0.5–5.0, step 0.5

The project uses a fixed split cache at:

```text
results/cache/split_arrays.npz
```

**Important:** Preserve the existing fixed split cache when reproducing the submitted experiments. Do not delete or regenerate it unless the group has explicitly decided to create a new split and rerun all affected experiments.

The intended evaluation protocol is:

1. Fit models and derive training-only statistics from training data.
2. Use validation data for configuration and hyperparameter selection.
3. Evaluate the selected configuration on the test data.
4. Calculate MAE and RMSE only on successfully predicted observations.
5. Report prediction coverage separately.
6. Use common-pair comparisons when prediction sets differ.

Original MovieLens user IDs and zero-based matrix indices are different identifiers. Use the mappings provided by the shared data-loading utilities; do not use original IDs directly as matrix indices.

## 6. Running the experiments

Run commands from the repository root.

### Section One

```powershell
py -m section1_statistical_analysis.rating_distribution
py -m section1_statistical_analysis.s1p2_corating_analysis
```

### Section Two

```powershell
py -m section2_neighborhood_cf.user_based.cs1_ranking_reversal
py -m section2_neighborhood_cf.significance_weighting.cs2_discount_factor
py -m section2_neighborhood_cf.user_based.cs3_neighborhood_size
py -m section2_neighborhood_cf.item_based.item_based_cf
```

### Section Three

```powershell
py -m section3_clustering_cf.kmeans.features_kmeans
py -m section3_clustering_cf.kmeans.cluster_vs_global_cf
py -m section3_clustering_cf.kmeans.k_sensitivity_analysis
py -m section3_clustering_cf.neighbor_preservation.np10_analysis
py -m section3_clustering_cf.missing_neighbor.boundary_relaxation
py -m section3_clustering_cf.complexity.complexity_analysis
py -m section3_clustering_cf.engineering_decision.final_engineering_decision
```

Some experiments depend on outputs generated by earlier experiments. In particular:

- Run the K-means feature and clustering experiment before cluster-restricted comparisons.
- Run neighbor-preservation and boundary-relaxation experiments before the final engineering decision.
- Run item-based CF before the final engineering decision.
- Run the complexity analysis after the required clustering and K-sensitivity outputs exist.

If an experiment fails, keep the complete error output and resolve the failure before proceeding to dependent experiments.

## 7. Results and generated outputs

Experiment outputs are saved under `results/`, in section-specific folders.

The outputs include experiment summaries, CSV tables, JSON metadata, prediction records, and visualizations. These are used as evidence for the corresponding assignment tasks and for the final comparative analysis.

Do not manually edit generated result files. If an experiment is rerun, retain a backup of the previous outputs and record which code version and configuration generated the new results.

## 8. Main shared utilities

The `utils/` directory contains shared project functionality, including:

- `config.py` — project paths, random seed, split settings, and experiment parameters.
- `data_loader.py` — dataset loading, cleaning, split access, and user statistics.
- `similarity.py` — user similarity calculations and neighborhood construction.
- `prediction.py` — rating prediction functions.
- `metrics.py` — evaluation metrics.

Refer to these shared utilities when reviewing or extending the experiments so that data handling and evaluation conventions remain consistent.

## 9. Acknowledgment and dataset citation

The dataset is provided by GroupLens Research, University of Minnesota. The original MovieLens dataset documentation requests acknowledgment of the dataset in publications.

Suggested dataset citation:

F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context*. ACM Transactions on Interactive Intelligent Systems, 5(4), Article 19. https://doi.org/10.1145/2827872

## 10. Project status

This README describes the repository, dataset, configuration, and execution commands. The final assignment report and final engineering-decision outputs should be included in the repository when completed.
