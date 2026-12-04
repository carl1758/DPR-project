import json

from src.evaluation.significance import paired_bootstrap


def main():
    baseline_path = input("Baseline JSON path: ").strip()
    new_path = input("New method JSON path: ").strip()

    with open(baseline_path, encoding="utf-8") as f:
        baseline = json.load(f)

    with open(new_path, encoding="utf-8") as f:
        new = json.load(f)

    for metric in ["recall", "reciprocal_rank"]:
        diff, interval, fraction = paired_bootstrap(baseline[metric], new[metric])

        print(metric)
        print("Mean difference (new minus baseline):", round(diff, 4))
        print("95% CI:", round(interval[0], 4), "to", round(interval[1], 4))
        print("Bootstrap fraction <= 0:", round(fraction, 4))
        print()


if __name__ == "__main__":
    main()