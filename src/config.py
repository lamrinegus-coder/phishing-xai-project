from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATASET_PATH = DATA_DIR / "PhiUSIIL_Phishing_URL_Dataset.csv"
VERIFIED_ONLINE_PATH = DATA_DIR / "verified_online.csv"
OPENPHISH_PATH = DATA_DIR / "openphish_feed.txt"
TOP_1M_PATH = DATA_DIR / "top-1m.csv"

# Dataset label convention:
#   0 = Phishing
#   1 = Legitimate
LABEL_PHISHING = 0
LABEL_LEGITIMATE = 1

DROP_COLS = ["FILENAME", "URL", "Domain", "TLD", "Title", "label"]

URL_ONLY_COLS = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "TLDLegitimateProb",
    "URLCharProb",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS",
]

COMMON_TLD_PROB = {
    "com": 0.52,
    "org": 0.08,
    "net": 0.05,
    "edu": 0.03,
    "gov": 0.02,
    "io": 0.02,
    "co": 0.03,
    "uk": 0.02,
    "de": 0.02,
}
MODELS_DIR = PROJECT_ROOT / "models"
STAGE1_MODEL_PATH = MODELS_DIR / "stage1_xgb_url_only.joblib"
STAGE2_MODEL_PATH = MODELS_DIR / "stage2_xgb_full.joblib"
MODEL_META_PATH = MODELS_DIR / "two_stage_meta.joblib"