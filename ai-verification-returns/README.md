# Who Can Afford to Verify?

**Paper:** "Who Can Afford to Verify? Credit Constraints and the Observed Returns to AI"
**Author:** Kodzovi Senu Abalo (World Bank)
**Status:** preliminary draft, not for citation. Parameters are illustrative, not calibrated.

| File | Contents |
|---|---|
| `paper.md`, `paper.docx`, `paper.pdf` | Draft paper (Word and PDF are built from the Markdown) |
| `01_verification_model.py` | Checks Propositions 1-4; generates Figures 1-4 and `results.txt` |
| `results.txt` | Every simulated number quoted in the paper |

Run `python3 01_verification_model.py` (Python 3.9+, `numpy`, `matplotlib`; a few seconds, fixed seeds).
Rebuild the Word file with `pandoc paper.md -o paper.docx`.
