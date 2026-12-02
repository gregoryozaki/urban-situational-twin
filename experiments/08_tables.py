"""Emit the LaTeX body of the replay and sensitivity tables from the CSV results."""

import sys

import pandas as pd
from common import RES

LANG = sys.argv[1] if len(sys.argv) > 1 else "en"
DEC = "," if LANG == "pt" else "."
NAMES = {
    "en": {"fifo": "FIFO", "confidence": "Confidence", "cluster": "Cell dedup.", "twin": "Twin (ours)",
           "twin-no-context": "no context", "twin-no-feedback": "no feedback", "twin-raw-text": "raw text", "twin-deferral": "deferral $\\tau{=}0.5$"},
    "pt": {"fifo": "FIFO", "confidence": "Confiança", "cluster": "Dedup. célula", "twin": "Gêmeo (nosso)",
           "twin-no-context": "sem contexto", "twin-no-feedback": "sem retorno", "twin-raw-text": "texto bruto", "twin-deferral": "adiamento $\\tau{=}0,5$"},
}[LANG]


def f(x, nd=2):
    return f"{x:.{nd}f}".replace(".", DEC)


def main() -> None:
    df = pd.read_csv(RES / "replay_runs.csv")
    df["vpe"] = df.validations / (df.confirmed_frac * df.events)
    g = df.groupby(["operators", "variant"])
    m, sd = g.mean(numeric_only=True), g.std(numeric_only=True)
    lines = []
    for ops in (1, 2):
        vs = ["fifo", "confidence", "cluster", "twin"]
        for j, v in enumerate(vs):
            a, b = m.loc[(ops, v)], sd.loc[(ops, v)]
            first = f"\\multirow{{4}}{{*}}{{{ops}}}" if j == 0 else ""
            ttc = f"{a.ttc_median_min:.0f}" if a.ttc_median_min > 100 else f(a.ttc_median_min, 1)
            lines.append(f"{first} & {NAMES[v]} & {f(a.confirmed_frac)} & {ttc}$\\pm${f(b.ttc_median_min, 1)} & {f(a.within_60_frac)} / {f(a.within_60_short_frac)} & {f(a.vpe, 1)} & {f(a.redundant_frac)} & {a.backlog_end:.0f} \\\\")
        lines.append("\\midrule")
    lines.append(f"\\multicolumn{{8}}{{l}}{{\\emph{{{'Ablations of the twin (1 operator)' if LANG == 'en' else 'Ablações do gêmeo (1 operador)'}}}}}\\\\")
    for v in ("twin-no-context", "twin-no-feedback", "twin-raw-text", "twin-deferral"):
        a, b = m.loc[(1, v)], sd.loc[(1, v)]
        lines.append(f" & {NAMES[v]} & {f(a.confirmed_frac)} & {f(a.ttc_median_min, 1)}$\\pm${f(b.ttc_median_min, 1)} & {f(a.within_60_frac)} / {f(a.within_60_short_frac)} & {f(a.vpe, 1)} & {f(a.redundant_frac)} & {a.backlog_end:.0f} \\\\")
    print("\n".join(lines))
    print("%% AUROC twin:", m.loc[(1, "twin")].twin_auroc, "no-context:", m.loc[(1, "twin-no-context")].twin_auroc,
          "no-feedback:", m.loc[(1, "twin-no-feedback")].twin_auroc)


if __name__ == "__main__":
    main()
