# Course: AIE425 - Intelligent Recommender Systems (Fall 2026-2027)
# Assignment: Neighborhood-Based Collaborative Filtering and Clustering-Based CF
# Group: 8
# Group Members:
# 1. Mostafa Karam Yehia - 222101620
# 2. Mohamed Mahmoud Ghalwash - 222101431
# 3. Amr Wael Abdelrazek Abdelaal Mohamed - 222101121

"""
AIE425 - Intelligent Recommender Systems
Shared configuration for the group assignment.

All paths are derived from the project root.
No individual student information belongs in shared code.
"""

from pathlib import Path
import json

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
RATINGS_FILE = DATASET_DIR / "ml-10M100K" / "ratings.dat"

RESULTS_DIR = PROJECT_ROOT / "results"
CACHE_DIR = RESULTS_DIR / "cache"

OUT_S2_CS1 = RESULTS_DIR / "section2_user_based_cs1"
OUT_S2_CS2 = RESULTS_DIR / "section2_significance_weighting_cs2"
OUT_S2_CS3 = RESULTS_DIR / "section2_user_based_cs3"
OUT_S3_KMEANS = RESULTS_DIR / "section3_kmeans"
OUT_S3_CF = RESULTS_DIR / "section3_cluster_vs_global_cf"

SPLIT_CACHE = CACHE_DIR / "split_arrays.npz"
CLEANING_REPORT = RESULTS_DIR / "dataset_cleaning_report.json"
TARGET_USERS_CSV = RESULTS_DIR / "target_users.csv"
BEST_CONFIG_JSON = RESULTS_DIR / "best_config_section2.json"

# Reproducibility
SEED = 425

# MovieLens rating scale
RATING_MIN = 0.5
RATING_MAX = 5.0
RATING_STEP = 0.5

# Duplicate handling
DUPLICATE_RULE = "keep_latest_timestamp"

# Data split
TEST_FRACTION = 0.20
VALIDATION_FRACTION = 0.20

# Target users
N_TARGET_USERS = 30
N_TARGET_PER_GROUP = 10
MIN_TRAIN_RATINGS_TARGET = 20
MIN_TEST_RATINGS_TARGET = 10

ACTIVITY_GROUPS = ("low", "medium", "high")

# Similarity methods
SIM_RAW_COSINE = "raw_cosine"
SIM_MC_COSINE = "mean_centered_cosine"
SIM_PEARSON = "pearson"

SIMILARITY_METHODS = (
    SIM_RAW_COSINE,
    SIM_MC_COSINE,
    SIM_PEARSON,
)

MIN_COMMON = {
    SIM_RAW_COSINE: 1,
    SIM_MC_COSINE: 1,
    SIM_PEARSON: 2,
}

# Experiment parameters
TOP_K_DEFAULT = 10
BETAS = (5, 10, 20, 40)
K_VALUES = (5, 10, 20, 40)
KMEANS_K_VALUES = (5, 10, 15, 20, 30, 50)

# Numerical conventions
USER_STD_DDOF = 0
DISPLAY_DECIMALS = 2


def ensure_dirs():
    """Create all required output directories."""
    directories = [
        RESULTS_DIR,
        CACHE_DIR,
        OUT_S2_CS1,
        OUT_S2_CS2,
        OUT_S2_CS3,
        OUT_S3_KMEANS,
        OUT_S3_CF,
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def save_best_config(config):
    """Save selected validation parameters as JSON."""
    ensure_dirs()

    with open(BEST_CONFIG_JSON, "w", encoding="utf-8") as file:
        json.dump(config, file, indent=4)


def load_best_config():
    """
    Load the configuration selected using validation data.

    If no selection file exists, return defaults clearly marked as defaults.
    These defaults must not be reported as validation-selected results.
    """
    if BEST_CONFIG_JSON.exists():
        with open(BEST_CONFIG_JSON, "r", encoding="utf-8") as file:
            config = json.load(file)

        config["source"] = "validation_selected"
        return config

    return {
        "similarity": SIM_MC_COSINE,
        "beta": 20,
        "k": 10,
        "source": "default_not_validation_selected",
    }


def fmt(value):
    """Format numeric values for display only."""
    return f"{value:.{DISPLAY_DECIMALS}f}"


if __name__ == "__main__":
    ensure_dirs()

    print("Project root:", PROJECT_ROOT)
    print("Ratings file:", RATINGS_FILE)
    print("Ratings file exists:", RATINGS_FILE.exists())
    print("Configuration initialized.")