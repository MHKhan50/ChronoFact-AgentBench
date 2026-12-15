"""Figure 2: gold label against predicted label for each model and condition (strict scoring), from the saved
agent predictions in results/agents-*/agent_predictions.csv.

  python paper/make_confusion_figure.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "figures"
CMAP = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#1f5fbf"])
GOLD = ["correct", "incorrect", "transitional"]
PRED = ["correct", "incorrect", "transitional", "abstain"]
MODELS = [("qwen2-5-3b", "qwen2.5:3b"), ("llama3-1-8b", "llama3.1:8b")]
CONDS = [("text", "text only"), ("tool_dates", "tool: dates"), ("tool_overlap", "tool: dates + overlap flags")]


def main():
    plt.rcParams.update({"font.size": 8})
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), dpi=200)
    for i, (slug, name) in enumerate(MODELS):
        d = pd.read_csv(ROOT / "results" / f"agents-{slug}" / "agent_predictions.csv")
        for j, (col, cname) in enumerate(CONDS):
            p = d[f"ollama_{col}_prediction"].where(d[f"ollama_{col}_prediction"].isin(PRED[:3]), "abstain")
            m = np.array([[((d.label == g) & (p == q)).sum() for q in PRED] for g in GOLD])
            ax = axes[i, j]
            ax.imshow(m, cmap=CMAP, vmin=0, vmax=50)
            for a in range(3):
                for b in range(4):
                    ax.text(b, a, m[a, b], ha="center", va="center", fontsize=8,
                            color="white" if m[a, b] > 30 else "black",
                            fontweight="bold" if a == b else "normal")
            ax.set_xticks(range(4), ["corr.", "incorr.", "trans.", "none"])
            ax.set_yticks(range(3), ["correct", "incorrect", "transitional"] if j == 0 else [""] * 3)
            acc = 100 * (p == d.label).mean()
            ax.set_title(f"{name}, {cname}\naccuracy {acc:.1f}%", fontsize=7.5)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 1:
                ax.set_xlabel("predicted")
        axes[i, 0].set_ylabel("gold label")
    fig.tight_layout()
    fig.savefig(OUT / "fig_confusion.png"); fig.savefig(OUT / "fig_confusion.pdf")
    print("wrote", OUT / "fig_confusion.png")


if __name__ == "__main__":
    main()


def code_figure():
    """Figure 3: outcome of the code-writing conditions (counts reported in Section 5 and Table 1)."""
    rows = [("qwen2.5:3b, write code", 0, 0), ("qwen2.5:3b, + one repair", 6, 2),
            ("llama3.1:8b, write code", 6, 4), ("llama3.1:8b, + one repair", 110, 47)]
    fig, ax = plt.subplots(figsize=(7.2, 2.4), dpi=200)
    for i, (lab, ran, right) in enumerate(rows):
        ax.barh(i, right, color="#5fa65a", label="code ran, label right" if i == 0 else None)
        ax.barh(i, ran - right, left=right, color="#e3a800", label="code ran, label wrong" if i == 0 else None)
        ax.barh(i, 150 - ran, left=ran, color="#d62728", label="no running code" if i == 0 else None)
        ax.text(152, i, f"{right}/150 right", va="center", fontsize=7.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xlim(0, 175); ax.set_xlabel("claims (of 150)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=3, fontsize=7.5, frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0))
    fig.tight_layout()
    fig.savefig(OUT / "fig_code.png"); fig.savefig(OUT / "fig_code.pdf")
    print("wrote", OUT / "fig_code.png")


if __name__ == "__main__":
    code_figure()
