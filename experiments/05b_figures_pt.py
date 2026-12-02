"""Figures for the paper (IEEE single-column width)."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import RES

plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
FIG = RES / "figures"
PAPER_FIG = RES.parent / "paper" / "figures"
FIG.mkdir(exist_ok=True)
C = {"raw": "#9a9a9a", "calibrated": "#1f5f99", "fifo": "#9a9a9a", "confidence": "#d08c2b", "twin": "#1f5f99", "cluster": "#5e8c31"}


def reliability(ax, p, y, label, color, bins=8):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 5:
            xs.append(conf[m].mean())
            ys.append((pred[m] == y[m]).mean())
    ax.plot(xs, ys, "o-", ms=3, lw=1.2, color=color, label=label)


def fig_calibration():
    d = np.load(RES / "text_probs_crossfit.npz")
    cal = json.loads((RES / "text_calibration.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.75))
    ax = axes[0]
    ax.plot([0, 1], [0, 1], ":", color="k", lw=0.8)
    for k in ("raw", "calibrated"):
        reliability(ax, d[k if k == "raw" else "cal"], d["y"], f"{ {'raw':'bruto','calibrated':'calibrado'}[k]}\nECE {cal[k]['ece']:.3f}", C[k])
    ax.set_xlabel("confiança")
    ax.set_ylabel("acurácia")
    ax.set_xlim(0.3, 1)
    ax.set_ylim(0.3, 1.02)
    ax.legend(frameon=False, fontsize=6, loc="upper left", handlelength=1.2)
    ax = axes[1]
    for k in ("raw", "calibrated"):
        rc = np.load(RES / f"rc_{k}.npz")
        ax.plot(rc["coverage"], rc["risk"], color=C[k], lw=1.2, label={"raw":"bruto","calibrated":"calibrado"}[k])
    ax.set_xlabel("cobertura")
    ax.set_ylabel("risco seletivo")
    ax.set_ylim(0, 0.25)
    ax.legend(frameon=False, fontsize=6, loc="upper left", handlelength=1.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(PAPER_FIG / "text_calibration_pt.pdf")


def fig_ttc():
    df = pd.read_csv(RES / "replay_runs.csv")
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.75), sharey=True)
    for ax, ops in zip(axes, (1, 2)):
        for v in ("fifo", "confidence", "twin", "cluster"):
            sub = df[(df.operators == ops) & (df.variant == v)]
            ttc = []
            for js in sub.ttc_json:
                ttc += [np.inf if x is None else x for x in json.loads(js)]
            ttc = np.sort(np.array(ttc))
            grid = np.linspace(0, 240, 241)
            ax.plot(grid, [(ttc <= g).mean() for g in grid], color=C[v], lw=1.2, ls="--" if v == "cluster" else "-", label={"fifo": "FIFO", "confidence": "confiança", "cluster": "dedup. por célula", "twin": "gêmeo (nosso)"}[v])
        ax.set_title(f"{ops} operador{'es' if ops > 1 else ''}", fontsize=8)
        ax.set_xlim(0, 240)
    axes[0].set_ylabel("eventos confirmados")
    fig.supxlabel("minutos desde o início do evento", fontsize=8)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=6, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), handlelength=1.6, columnspacing=1.0)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.88))
    fig.savefig(PAPER_FIG / "time_to_confirmation_pt.pdf")


if __name__ == "__main__":
    fig_calibration()
    fig_ttc()
