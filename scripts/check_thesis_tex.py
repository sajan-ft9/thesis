"""Static checks for thesis_v2/ (no LaTeX installation needed).

Fails if:
  * a capitalised custom macro used in the text is not defined (numbers.tex or main.tex);
  * a \\ref/\\label, \\cite/\\bibitem, \\input or \\includegraphics target is missing;
  * braces are unbalanced in a file;
  * a decimal number appears in chapter or abstract prose outside the generated macros
    (heuristic guard against hand-typed results).

Run:  python scripts/check_thesis_tex.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

T = Path(__file__).resolve().parents[1] / (sys.argv[1] if len(sys.argv) > 1 else "thesis_v2")
STD_UPPER = {"Bigl", "Bigr", "Bigg", "Biggl", "Biggr", "LaTeX", "TeX", "Huge", "Large", "LARGE", "Delta", "UrlBreaks",
             "IEEEauthorblockN", "IEEEauthorblockA"}
# Numbers quoted from cited literature or licences (not results of this study).
QUOTED = {"70.5", "1.8", "4.0"}
# Literal design parameters allowed in prose (not results): fixed by the protocol / configs.
ALLOWED_LITERALS = {"0.95", "0.90", "0.01", "0.02", "0.05", "0.5", "0.3", "0.2", "0.1",
                    "12.13", "2.12.0", "0.27.0", "1.9.0", "1.17.1", "2.4.6", "3.0.2", "3.11.0",
                    "26.6.2", "2.0", "3.12.13", "1.0", "0.9"}


def strip_comments(text: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", text)


def main() -> int:
    files = sorted(T.rglob("*.tex"))
    src = {f: strip_comments(f.read_text()) for f in files}
    alltext = "\n".join(src.values())
    defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", alltext))
    errors: list[str] = []

    for f, text in src.items():
        if f.name == "numbers.tex":
            continue
        for name in set(re.findall(r"\\([A-Z][A-Za-z]+)", text)):
            if name not in defined and name not in STD_UPPER:
                errors.append(f"{f.relative_to(T)}: undefined macro \\{name}")
        depth = 0
        for ch in re.sub(r"\\[{}]", "", text):
            depth += ch == "{"
            depth -= ch == "}"
            if depth < 0:
                break
        if depth != 0:
            errors.append(f"{f.relative_to(T)}: unbalanced braces ({depth:+d})")

    labels = set(re.findall(r"\\label\{([^}]+)\}", alltext))
    for ref in set(re.findall(r"\\ref\{([^}]+)\}", alltext)):
        if ref not in labels:
            errors.append(f"missing \\label for \\ref{{{ref}}}")
    keys = set(re.findall(r"\\bibitem\{([^}]+)\}", alltext))
    for group in re.findall(r"\\cite\{([^}]+)\}", alltext):
        for k in group.split(","):
            if k.strip() not in keys:
                errors.append(f"missing \\bibitem for \\cite{{{k.strip()}}}")
    unused = keys - {k.strip() for g in re.findall(r"\\cite\{([^}]+)\}", alltext) for k in g.split(",")}
    for k in sorted(unused):
        errors.append(f"reference never cited: {k}")
    for inp in re.findall(r"\\input\{([^}]+)\}", alltext):
        if not (T / f"{inp}.tex").exists() and not (T / inp).exists():
            errors.append(f"missing \\input file: {inp}")
    for g in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", alltext):
        if not any((T / "figures" / f"{g}{ext}").exists() for ext in ("", ".pdf", ".png", ".jpeg", ".jpg")):
            errors.append(f"missing figure: {g}")

    prose_files = ([*sorted((T / "chapters").glob("*.tex")), T / "frontmatter/abstract.tex"]
                   if (T / "chapters").is_dir() else [T / "main.tex"])
    for f in prose_files:
        prose = re.sub(r"\\input\{[^}]+\}", "", src[f])
        prose = re.sub(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", "", prose, flags=re.S)
        prose = re.sub(r"\d+\.\d+\\(?:textwidth|linewidth|columnwidth)", "", prose)
        for num in re.findall(r"(?<![\w.\\{-])(\d+\.\d+)(?![\w.])", prose):
            if num not in ALLOWED_LITERALS | QUOTED:
                errors.append(f"{f.relative_to(T)}: hand-typed decimal {num} (use a generated macro)")

    for e in errors:
        print("ERROR", e)
    print(f"checked {len(files)} files, {len(defined)} macros, {len(labels)} labels, {len(keys)} references:",
          "OK" if not errors else f"{len(errors)} problem(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
