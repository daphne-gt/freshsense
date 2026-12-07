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
- [ ] Commit the exact notebook used for the run (`notebooks/`), then remove the [MISSING] note in Section III-B.
- [ ] Send the missing training facts so the yellow [MISSING] boxes can be filled: batch size, stage-1 learning
      rate, validation split size, training hardware/time, train counts per class as loaded.
- [ ] Confirm that `errors.png` (Fig. 6) comes from MobileNetV2.

## 2. Daphné - regression  ✅ done (measured on simulated data)

## 3. Radu - app  ✅ real screenshot with the CNN is in the blog (Fig. 10)
- [ ] Optional: replace it with a screenshot using one of your own photos.
- [ ] `python -m pytest tests -q` passes (2 tests).

## 4. Sygne - metadata, video link, PDF
- [ ] Fill `docs/members.json` (surnames, departments, emails; check university name) →
      `python scripts/update_blog.py` → output must say **"No placeholders left."**
- [ ] Record the video with `docs/VIDEO_SCRIPT.md` (< 10 min), upload to YouTube as **Unlisted**.
- [ ] `python scripts/update_blog.py --video https://youtu.be/XXXXXXXXXXX`
- [ ] Export the PDF: `python scripts/export_pdf.py --png` → `FreshSense_Final_Blog.pdf` must report **≥ 4 pages**
      (currently 9). Open it and check: two columns, no yellow boxes, figures readable.
      Manual alternative: open `index.html` in Chrome → Ctrl/Cmd+P → Save as PDF, A4, Margins Default,
      Scale 100, **Background graphics on**.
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
