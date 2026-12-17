"""Central settings: paths, feature names, valid ranges and labels."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "students.csv"
MODEL_PATH = ROOT / "models" / "readiness_model.joblib"
REPORT_DIR = ROOT / "reports"

RANDOM_STATE = 42
TARGET = "readiness"
# Order matters: index 0 = lowest readiness, index 2 = highest.
CLASSES = ["Not Ready", "Almost Ready", "Ready"]

# feature name -> (label, minimum, maximum, default, group)
FEATURES = {
    "cgpa":               ("CGPA (out of 10)",             4.0, 10.0,  7.0, "Academics"),
    "tenth_pct":          ("10th percentage",             40.0, 100.0, 75.0, "Academics"),
    "twelfth_pct":        ("12th / Diploma percentage",   40.0, 100.0, 72.0, "Academics"),
    "active_backlogs":    ("Active backlogs",               0,    8,     0,  "Academics"),
    "programming":        ("Programming skill (0-10)",      0,   10,     5,  "Technical skills"),
    "dsa":                ("Data structures & algorithms (0-10)", 0, 10, 5,  "Technical skills"),
    "database_sql":       ("Database / SQL (0-10)",         0,   10,     5,  "Technical skills"),
    "core_subjects":      ("Core CS subjects (0-10)",       0,   10,     5,  "Technical skills"),
    "certifications":     ("Certifications",                0,   10,     1,  "Experience"),
    "projects":           ("Projects completed",            0,   10,     2,  "Experience"),
    "internships":        ("Internships",                   0,    4,     0,  "Experience"),
    "aptitude_score":     ("Aptitude test score (0-100)",   0,  100,    60,  "Preparation"),
    "communication":      ("Communication skill (0-10)",    0,   10,     5,  "Preparation"),
    "mock_interviews":    ("Mock interviews attended",      0,   20,     2,  "Preparation"),
    "prep_hours_week":    ("Preparation hours per week",    0,   50,    10,  "Preparation"),
}
FEATURE_NAMES = list(FEATURES)

# Features a student can realistically improve now (used for skill-gap analysis).
# 10th and 12th marks are fixed history, so they are excluded.
ACTIONABLE = [f for f in FEATURE_NAMES if f not in ("tenth_pct", "twelfth_pct")]

# Features where a LOWER value is better.
LOWER_IS_BETTER = {"active_backlogs"}
