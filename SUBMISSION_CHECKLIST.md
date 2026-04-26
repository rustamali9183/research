# Submission Checklist

Use this list before clicking "Submit" on the journal portal.

---

## A. Paper personalisation (must do)

In [paper/paper.tex](paper/paper.tex), replace these placeholders with
your real values:

- [ ] `Your Name` → your full name
- [ ] `Your University Name` → your institution
- [ ] `City, Country` → your city, country
- [ ] `your.email@example.com` → your institutional email
- [ ] `Supervisor Name`, `supervisor@example.com` (or remove the
  second `\IEEEauthorblockN` block if you are sole author)

Same fields in [paper/cover_letter.tex](paper/cover_letter.tex) and
[paper/cover_letter.txt](paper/cover_letter.txt).

---

## B. Compile on Overleaf

1. Go to https://www.overleaf.com → **New Project → Upload Project**.
2. Upload `overleaf_upload.zip` (already built in the project root).
3. In Overleaf: Menu → **Main document** → set to `paper/paper.tex`.
4. Click **Recompile**. The PDF should build cleanly.
5. Check: 6 result tables, 8 figures, all references resolve (no
   `[?]` markers), abstract fits in one page.

---

## C. Plagiarism check (target: < 15% similarity)

1. Download the compiled PDF from Overleaf.
2. Run through one of:
   - **Turnitin** (via your university)
   - **Quillbot Plagiarism Checker** (free 1-page; paid for full)
   - **DupliChecker** / **Smallseotools** (free, less reliable)
3. Anything flagged > 20% similarity → paraphrase using your own
   words. The safest sections to rephrase if flagged are:
   - Dataset descriptions (PID / ESDR paragraphs in §III)
   - Definitions of metrics (§IV-F)
   - Bullet descriptions of the 9 algorithms (§IV-C)
4. Recompile, re-check, repeat until < 15%.

I have already rephrased the highest-risk stock phrases in the
abstract, introduction, and SMOTE description.

---

## D. Final manuscript review

- [ ] Title is < 15 words (current title is fine)
- [ ] Abstract is 150–250 words (current ≈ 200)
- [ ] All tables reference numbers match the CSVs in `results/`
- [ ] All figures readable when printed at A4
- [ ] References list has no broken DOIs (manual check on bib entries)
- [ ] Spell-check: open paper.tex in VS Code, run extension or grammarly

---

## E. Files to attach when submitting (typical journal portal)

| File | Source |
|------|--------|
| Manuscript PDF | Overleaf → Download PDF |
| Source `.tex` + `.bib` | `paper/paper.tex`, `paper/references.bib` |
| Cover letter | [paper/cover_letter.txt](paper/cover_letter.txt) (paste into the form) or [paper/cover_letter.tex](paper/cover_letter.tex) (PDF) |
| Code & data link | Upload project to GitHub / Zenodo, paste link |
| Author declaration | Sign whatever the journal sends |

---

## F. Targeted journals (low-barrier, fast turnaround)

| Journal | Avg. review time | Open access fee | Notes |
|---------|------------------|-----------------|-------|
| **IJRASET** | 3–5 days | ~₹1500 | Cover letter already drafted |
| **IRJET** | 2–3 days | ~₹1500 | Same template works |
| **IJSER** | 5–10 days | ~₹2000 | Slightly stricter formatting |
| **Indian Journal of Computer Science** | 2–4 weeks | Varies | Better reputation, longer queue |

Submit to **one journal at a time** (multiple simultaneous
submissions = ethical violation).

---

## G. After acceptance

- Upload code to GitHub: make `data/` and `.venv/` `.gitignore`d.
- Add the published DOI to your CV / LinkedIn.
- Keep the PDF + Turnitin report in a single folder for your viva.
