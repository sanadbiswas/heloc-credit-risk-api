"""Project-wide constants."""

DATA_ID = 45553
TARGET = "RiskPerformance"
BAD_LABEL = "Bad"
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5

N_PERMUTATIONS = 200
ALPHA = 0.10

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "heloc-model-comparison"

TUNING_EXPERIMENT_NAME = "heloc-xgboost-tuning"

N_TRIALS = 50
CACHE_DIR = ".cache"
BEST_PARAMS_PATH = "reports/best_params.json"

APPROVAL_RATE = 0.50
N_BINS = 10
POLICY_PATH = "reports/policy.json"
CALIBRATION_PLOT_PATH = "reports/calibration.png"

N_BOOTSTRAP = 2000
MODEL_PATH = "models/heloc_model.joblib"
TEST_METRICS_PATH = "reports/test_metrics.json"


MAX_REASONS = 4

DEFAULT_XGB_PARAMS = {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.05}


SPECIAL_CODES = [-7, -8, -9]
CAT_FEATURES = []

# Data dictionary: feature -> (smallest, largest) valid value. None means no limit.
# Source: FICO HELOC data dictionary, checked against training data in explore.py.
# The two NetFraction features can exceed 100, because a balance can exceed its limit.
VALID_RANGES = {
    "ExternalRiskEstimate": (0, 100),
    "MSinceOldestTradeOpen": (0, None),
    "MSinceMostRecentTradeOpen": (0, None),
    "AverageMInFile": (0, None),
    "NumSatisfactoryTrades": (0, None),
    "NumTrades60Ever2DerogPubRec": (0, None),
    "NumTrades90Ever2DerogPubRec": (0, None),
    "PercentTradesNeverDelq": (0, 100),
    "MSinceMostRecentDelq": (0, None),
    "MaxDelq2PublicRecLast12M": (0, 9),
    "MaxDelqEver": (1, 9),
    "NumTotalTrades": (0, None),
    "NumTradesOpeninLast12M": (0, None),
    "PercentInstallTrades": (0, 100),
    "MSinceMostRecentInqexcl7days": (0, None),
    "NumInqLast6M": (0, None),
    "NumInqLast6Mexcl7days": (0, None),
    "NetFractionRevolvingBurden": (0, None),
    "NetFractionInstallBurden": (0, None),
    "NumRevolvingTradesWBalance": (0, None),
    "NumInstallTradesWBalance": (0, None),
    "NumBank2NatlTradesWHighUtilization": (0, None),
    "PercentTradesWBalance": (0, 100),
}
