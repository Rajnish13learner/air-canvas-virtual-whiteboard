# Figures

This folder holds the screenshots used in the report and the user manual:
the raw webcam frame, the same frame with MediaPipe's 21 landmarks, one image
per gesture, the shape-correction before/after pair, and the exported page.

**They are not committed to this repository.** They are photographs of the
author and their room, so they are published nowhere; they ship only inside the
submission archive. `.gitignore` excludes `*.png` here.

To generate your own set, with your own camera:

```bash
python make_figures.py
```

It walks through twelve guided steps and writes every figure here, together
with `FIGURES.md` describing what each one shows. If you have no working
camera, `python make_figures.py --synthetic` produces a clearly-watermarked
stand-in set using a hand built from numbers rather than pixels.
