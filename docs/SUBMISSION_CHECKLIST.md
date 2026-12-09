# Final submission checklist - deadline **Wednesday 9 December 2026**
(LMS upload of the final blog PDF + printed copy for the oral presentation)

All commands run from the repository root.

## 0. Setup (once, ~10 min)
```bash
git clone https://github.com/daphne-gt/freshsense.git && cd freshsense
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-ml.txt -r app/backend/requirements.txt pypdf playwright
python -m playwright install chromium
```

## 1. Clara - CNN  ✅ done (results imported on Dec 7)
- [x] Real results in the blog (Table IV, Fig. 3–6), models in `models/`.
- [x] Training notebook committed: `notebooks/training_finaldatas.ipynb` (all facts of Table III come from it).

## 2. Daphné - regression  ✅ done (measured on simulated data)

## 3. Radu - app  ✅ real screenshot with the CNN is in the blog (Fig. 10)
- [ ] Optional: replace it with a screenshot using one of your own photos.
- [ ] `python -m pytest tests -q` passes (2 tests).

## 4. Sygne - metadata, video link, PDF
- [x] `docs/members.json` filled (names, departments, emails).
- [ ] Record the video with `docs/VIDEO_SCRIPT.md` and `FreshSense_Presentation.pptx` (< 10 min), upload to YouTube as **Unlisted**.
- [ ] `python scripts/update_blog.py --video https://youtu.be/XXXXXXXXXXX` → output must say **"No placeholders left."**
- [ ] Export the PDF: `python scripts/export_pdf.py --png` (blog design; `--style ieee` gives the IEEE two-column version) → `FreshSense_Final_Blog.pdf` must report **≥ 4 pages**
      (currently 9). Open it and check: two columns, no yellow boxes, figures readable.
      Manual alternative: open `index.html` in Chrome → Ctrl/Cmd+P → Save as PDF, A4, Margins Default,
      Scale 100, **Background graphics on**.
- [ ] Merge pull request #1 (`final-deliverables` → `main`): until then `main` still holds the old draft blog.
- [ ] Publish the blog: GitHub repo → Settings → Pages → Deploy from branch `main` / root
      → blog at `https://daphne-gt.github.io/freshsense/`.

## 5. Commit & submit (Dec 8 evening at the latest)
```bash
git add -A && git commit -m "Final results, screenshots, metadata and video link" && git push
```
- [ ] Upload `FreshSense_Final_Blog.pdf` to LMS (name it e.g. `ITE351_FreshSense_Final.pdf`).
- [ ] Print one copy (A4, double-sided OK, colour preferred for the figures).
- [ ] Dec 9: oral presentation, Building 304, Room 214 - check the time slot in the course spreadsheet;
      bring the printed copy and a laptop with the app running (backup: the video).
