# Thesis (v2): Does Full-Precision Evidence Survive INT8 Deployment?

Self-contained LaTeX source of the MIT thesis, in the Patan Multiple Campus format
(Times 12pt, 1.5 spacing, margins L 1.2in / R,T,B 1in, mandated chapter structure).
Nothing here depends on the old thesis files.

```
main.tex            preamble (college format) + document structure; title/name/date at the top
numbers.tex         GENERATED: every number quoted in the text, as a macro (e.g. \EffQatAuc)
tables/             GENERATED: all results tables
figures/            GENERATED figures (PDF) + college logo
frontmatter/        title, declaration, recommendation, approval, acknowledgement, abstract, abbreviations
chapters/           ch1_introduction ... ch6_conclusion
references.tex      verified references only (see reports/LITERATURE_REVIEW.md)
appendix.tex        A: reproducibility manifest, B: protocol amendments and deviations
```

## Compile

No local TeX is needed. On Overleaf: upload this folder (or a zip of it), set the main
document to `main.tex`, compiler pdfLaTeX, and compile twice (for the table of contents and
references). Locally: `pdflatex main && pdflatex main`.

## Rules for editing

- **Never type a result by hand.** Results come from `numbers.tex` and `tables/`. To change a
  number, change the analysis and regenerate:
  ```bash
  python scripts/make_thesis_tables.py      # numbers.tex + tables/
  python scripts/make_thesis_figures.py     # results/patient_split/figures_thesis/
  cp results/patient_split/figures_thesis/*.pdf thesis_v2/figures/
  ```
- **Run the checker before compiling:** `python scripts/check_thesis_tex.py` fails on undefined
  macros, missing labels/references/figures, unbalanced braces, uncited references, and decimal
  numbers typed into the prose.
- Title, name, supervisor and date are set once in `main.tex` (`\ThesisTitle`, `\StudentName`,
  `\SupervisorName`, `\SubmissionDate`).
