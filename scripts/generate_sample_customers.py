"""Generate DataPilot's public sample from fictional population assumptions."""

import argparse
import csv
from pathlib import Path
from random import Random


SEED = 81027
COLUMNS = ("CustomerID", "Genre", "Age", "Annual Income (k$)", "Spending Score (1-100)")
# Size and (mean, standard deviation) for age, annual income and spending score.
PROFILES = (
    (38, (24, 6), (38, 12), (66, 17)),
    (42, (37, 9), (57, 14), (54, 14)),
    (44, (53, 9), (54, 14), (30, 14)),
    (38, (42, 9), (104, 17), (75, 13)),
    (38, (52, 9), (100, 17), (31, 13)),
)
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "assets" / "sample_data" / "sample_customers.csv"


def generate_customers():
    rng = Random(SEED)
    customers = []
    for count, age_profile, income_profile, score_profile in PROFILES:
        start = len(customers)
        while len(customers) - start < count:
            age = round(rng.gauss(*age_profile))
            income = rng.gauss(*income_profile) + 0.20 * (age - age_profile[0])
            score = rng.gauss(*score_profile) + 0.15 * (income - income_profile[0])
            income, score = round(income), round(score)
            if 18 <= age <= 74 and 16 <= income <= 145 and 1 <= score <= 100:
                customers.append((rng.choice(("Female", "Male")), age, income, score))
    rng.shuffle(customers)
    return [(customer_id, *row) for customer_id, row in enumerate(customers, 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    output = parser.parse_args().output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(generate_customers())


if __name__ == "__main__":
    main()
