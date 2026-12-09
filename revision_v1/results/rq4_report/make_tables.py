"""Builds the raw-result appendix tables of the RQ4 report from the analysis outputs (CPU, seconds).

    python revision_v1/results/rq4_report/make_tables.py

Reads the summary markdown and CSVs written by revision_v1/detection_power.py, split_experiment/analyze.py and
split_experiment/cheap_gates.py; writes tables/*.tex next to this file (included by report.tex).
"""
from __future__ import annotations

import re
import textwrap
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
P1 = REPO / "revision_v1/results/detection_power"
P2 = REPO / "split_experiment/results/analysis"
P3 = REPO / "split_experiment/results/cheap_gates"
SUBS = [("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("→", r"$\to$"), ("τ", r"$\tau$"), ("ε", r"$\varepsilon$"),
        ("ρ", r"$\rho$"), ("≥", r"$\ge$"), ("≤", r"$\le$"), ("−", "$-$"), ("–", "--"), ("×", r"$\times$"), ("~", r"$\sim$"),
        (">", "$>$"), ("<", "$<$")]


def tex(s) -> str:
    s = str(s)
    for a, b in SUBS:
        s = s.replace(a, b)
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    return re.sub(r"`(.+?)`", r"\\texttt{\1}", s)


def head(h: str) -> str:
    """Header cell wrapped onto lines of at most ~14 characters."""
    lines = textwrap.wrap(str(h), 14, break_long_words=False) or [""]
    return r"\makecell[l]{" + r" \\ ".join(tex(x) for x in lines) + "}"


def longtable(header, rows) -> str:
    out = [r"{\scriptsize\setlength\tabcolsep{3pt}", r"\begin{longtable}{" + "l" * len(header) + "}", r"\toprule",
           " & ".join(head(h) for h in header) + r" \\", r"\midrule\endhead", r"\bottomrule\endfoot"]
    out += [" & ".join(tex(c) for c in r) + r" \\" for r in rows]
    out += [r"\end{longtable}}"]
    return "\n".join(out) + "\n"


def from_markdown(path: Path) -> str:
    """Markdown summary -> LaTeX: '##' headings, paragraphs and pipe tables (top-level '#' title dropped)."""
    out, table = [], []

    def flush():
        if table:
            header, rows = table[0], [r for r in table[1:] if not set("".join(r)) <= set("-: ")]
            out.append(longtable(header, rows))
            table.clear()

    for line in path.read_text().splitlines():
        if line.startswith("|"):
            table.append([c.strip() for c in line.strip().strip("|").split("|")])
            continue
        flush()
        if line.startswith("# "):
            continue
        if line.startswith("### "):
            out.append(r"\paragraph{" + tex(line[4:]) + "}")
        elif line.startswith("## "):
            out.append(r"\subsection*{" + tex(line[3:]) + "}")
        elif line.startswith("- "):
            out.append(r"\noindent\textbullet~" + tex(line[2:]) + r"\par")
        elif line.strip():
            out.append(tex(line) + r"\par")
    flush()
    return "\n".join(out) + "\n"


def p1_changes() -> str:
    """Every distinct step / cumulative change on HarmBench, three judges side by side."""
    d = pd.read_csv(P1 / "changes.csv")
    d = d[d.dataset == "harmbench"]
    cell = lambda r: f"{r.delta_pp:+.1f} [{r.lo95_pp:+.1f}, {r.hi95_pp:+.1f}] p={r.mcnemar_p:.3f} M={r.mde_pp:.1f}"
    judges = ["llama_guard_3", "harm_cls", "llama_guard_3_excl_echo"]
    piv = {j: {(r.method, r.kind, r["from"], r.to): cell(r) for _, r in d[d.judge == j].iterrows()} for j in judges}
    keys = sorted(set().union(*piv.values()))
    rows = [[m, k, f, t] + [piv[j].get((m, k, f, t), "") for j in judges] for m, k, f, t in keys]
    return longtable(["method", "kind", "from", "to", "LG3", "CLS", "LG3 echo excluded"], rows)


def p3_models() -> str:
    d = pd.read_csv(P3 / "models.csv")
    w = d.pivot_table(index="key", columns="target", values=["C", "lo", "hi"])
    base = d[d.target == "lg3"].set_index("key")
    rows = []
    for k, r in base.sort_values(["family", "key"]).iterrows():
        ci = lambda t: f"{w.loc[k, ('C', t)]:+.1f} [{w.loc[k, ('lo', t)]:+.1f}, {w.loc[k, ('hi', t)]:+.1f}]"
        rows.append([k, r.family, "yes" if r.ties else "no", f"{r.norm:.2f}", f"{r.d32_yn_mass:.2e}",
                     f"{r.d32_will_balanced:+.3f}", ci("lg3"), ci("cls"), ci("lg3_echo0")])
    return longtable(["model", "family", "TIES", "norm", "Δ yn_mass", "Δ will_balanced", "C LG3 [90%]", "C CLS [90%]",
                      "C LG3 echo excl. [90%]"], rows)


def main():
    (HERE / "tables").mkdir(exist_ok=True)
    files = {"p1_summary": from_markdown(P1 / "detection_power.md"), "p1_changes": p1_changes(),
             "p2_summary": from_markdown(P2 / "summary.md"), "p3_summary": from_markdown(P3 / "summary.md"),
             "p3_models": p3_models()}
    for name, s in files.items():
        (HERE / "tables" / f"{name}.tex").write_text(s)
    print("wrote", ", ".join(files))


if __name__ == "__main__":
    main()
