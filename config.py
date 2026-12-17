"""Settings used in the manuscript experiments (for reference and for scripts/).

The notebooks in notebooks/paper/ define these values inline. This file records them in one
place; it does not drive the notebooks.
"""

# Data
DATASET_PATH = "datasets/NEU-DET"              # class sub-folders under train/images and validation/images
SPLIT_MANIFEST = "splits/neu_seed42_splits.json"  # frozen split; see splits/README.md
SPLIT_SHA256 = "31aa935d6ccb2609aba2ae053d07432a2902287a35e46e3cc4eeb9276a8dca2e"
SEED = 42
CLASS_NAMES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]

# EAMSC-BS (handcrafted features computed on native 200 x 200 grayscale images)
CANNY_THRESHOLDS = (40, 120)
GAUSSIAN_KERNEL = (3, 3)
MAX_CONTOURS = 20
SPLINE_SMOOTHING = "s = max(1, 0.05 * m * N)"
SMOOTHING_MULTIPLIERS = (0.5, 1.0, 2.0)

# SimCLR (manuscript section 2.8)
BACKBONE = "resnet18"          # weights=None (trained from scratch)
SIMCLR_IMAGE_SIZE = 224
SIMCLR_BATCH_SIZE = 32
SIMCLR_EPOCHS = 50
SIMCLR_LEARNING_RATE = 1e-3    # Adam
SIMCLR_TEMPERATURE = 0.5
PROJECTION_HEAD = (512, 512, 128)

# Downstream classifier grid (selected on validation macro-F1)
CLASSIFIER_GRID = {
    "LogisticRegression": {"C": [0.1, 1.0, 10.0], "max_iter": 5000, "class_weight": "balanced"},
    "SVM_RBF": {"C": [0.1, 1.0, 10.0], "gamma": "scale", "class_weight": "balanced"},
    "RandomForest": {"n_estimators": [300, 500], "class_weight": "balanced_subsample"},
    "ExtraTrees": {"n_estimators": [300, 500], "class_weight": "balanced"},
}
