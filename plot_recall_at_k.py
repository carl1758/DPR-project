import json
import os

import matplotlib.pyplot as plt


def recall_at_k(relevancies, n_relevant, k):
    total = 0
    for row, n in zip(relevancies, n_relevant):
        total += sum(row[:k]) / n
    return total / len(n_relevant)


def main():
    dataset = input("Dataset: ").strip()
    ks = range(1, 101)
    table_ks = [1, 5, 10, 20, 50, 100]
    curves = {}

    while True:
        run = input("Run (label=path, blank when done): ").strip()
        if run == "":
            break

        label, path = run.split("=", 1)
        with open(path.strip(), encoding="utf-8") as f:
            data = json.load(f)

        values = []
        for k in ks:
            values.append(recall_at_k(data["relevancies"], data["n_relevant"], k))
        curves[label.strip()] = values

    fig, ax = plt.subplots(figsize=(8, 5))

    for label, values in curves.items():
        ax.plot(ks, values, label=label)

        print(label)
        for k in table_ks:
            print("k =", k, "recall =", round(values[k - 1], 4))
        print()

    ax.set_xscale("log")
    ax.set_xticks(table_ks, labels=[str(k) for k in table_ks])
    ax.set_xlabel("k")
    ax.set_ylabel("recall@k")
    ax.set_title(f"Standard recall@k on {dataset} validation")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    os.makedirs("outputs/figures", exist_ok=True)
    out = f"outputs/figures/recall_at_k_{dataset.lower()}"
    fig.savefig(out + ".png", dpi=150)
    fig.savefig(out + ".pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()