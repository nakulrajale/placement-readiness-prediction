"""Create a SYNTHETIC student dataset.

No public dataset has exactly these attributes, so records are simulated.
The labelling rule below is an assumption made for this project, not real
placement data. Replace data/students.csv with real records when available.

Run:  python -m src.data_generator
"""
import argparse

import numpy as np
import pandas as pd

from .config import CLASSES, DATA_PATH, FEATURE_NAMES, FEATURES, RANDOM_STATE, TARGET


def generate(n_samples: int = 5000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_samples

    # A hidden "ability" value makes related attributes move together.
    ability = rng.normal(0, 1, n)

    def noisy(mean, spread, weight=0.6):
        mix = weight * ability + np.sqrt(1 - weight**2) * rng.normal(0, 1, n)
        return mean + spread * mix

    def count(base, weight=0.3):
        return rng.poisson(base * np.exp(weight * ability))

    df = pd.DataFrame({
        "cgpa": noisy(7.3, 1.0),
        "tenth_pct": noisy(76, 10, 0.5),
        "twelfth_pct": noisy(73, 11, 0.5),
        "active_backlogs": count(0.5, -0.8),
        "programming": noisy(5.5, 2.0, 0.6),
        "dsa": noisy(4.8, 2.2, 0.6),
        "database_sql": noisy(5.4, 2.0, 0.5),
        "core_subjects": noisy(5.5, 1.8, 0.6),
        "certifications": count(1.6),
        "projects": count(2.2),
        "internships": count(0.6, 0.5),
        "aptitude_score": noisy(60, 16, 0.5),
        "communication": noisy(5.6, 1.9, 0.3),
        "mock_interviews": count(3.0),
        "prep_hours_week": noisy(14, 8, 0.3),
    })

    # Keep every column inside its valid range and use sensible precision.
    for name in FEATURE_NAMES:
        _, low, high, default, _ = FEATURES[name]
        df[name] = df[name].clip(low, high)
        df[name] = df[name].round(2) if isinstance(default, float) else df[name].round().astype(int)

    # Assumed labelling rule: weighted score + interactions + random noise.
    score = (
        1.6 * (df.cgpa - 7) / 1.0
        + 1.4 * (df.programming - 5) / 2
        + 1.5 * (df.dsa - 5) / 2
        + 0.6 * (df.database_sql - 5) / 2
        + 0.6 * (df.core_subjects - 5) / 2
        + 1.1 * (df.aptitude_score - 60) / 16
        + 1.0 * (df.communication - 5) / 2
        + 0.7 * np.minimum(df.projects, 4) / 2
        + 0.8 * np.minimum(df.internships, 2)
        + 0.3 * np.minimum(df.certifications, 3)
        + 0.5 * np.minimum(df.mock_interviews, 8) / 4
        + 0.4 * (df.prep_hours_week - 14) / 8
        + 0.2 * (df.tenth_pct - 75) / 10
        + 0.2 * (df.twelfth_pct - 72) / 10
        - 1.8 * df.active_backlogs
        # Strong coding counts for more when it is backed by projects.
        + 0.5 * ((df.programming >= 7) & (df.projects >= 3))
        # Weak communication holds back otherwise strong candidates.
        - 1.5 * ((df.communication <= 3) & (df.cgpa >= 7.5))
    )
    score += rng.normal(0, 1.0, n)

    low_cut, high_cut = np.quantile(score, [0.35, 0.70])
    df[TARGET] = np.select(
        [score < low_cut, score < high_cut], CLASSES[:2], default=CLASSES[2]
    )
    return df


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic student data")
    parser.add_argument("--samples", type=int, default=5000)
    args = parser.parse_args()

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate(args.samples)
    df.to_csv(DATA_PATH, index=False)
    print(f"Saved {len(df)} rows to {DATA_PATH}")
    print(df[TARGET].value_counts())


if __name__ == "__main__":
    main()
