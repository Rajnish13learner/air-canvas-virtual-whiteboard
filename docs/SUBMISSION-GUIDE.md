# Submission guide — do these in order

Everything is built. What remains is **capturing real screenshots with your own
camera** and packaging. Budget about 30 minutes.

---

## The confusion, answered first

> *"What do I upload for input image and output image?"*

Your project's input is **live video**, not a file you pick. So the "input
image" is **a frame captured from your webcam** — and the marks are for showing
*what the system consumes* and *why it must be live video*.

| Rubric item | What to upload | File |
|---|---|---|
| **Input image** | A raw webcam frame, unprocessed | `01_input_raw_frame.png` |
| **Input image — necessity** | The same frame with the 21 landmarks and finger pattern drawn on | `02_input_landmarks.png` |
| **Output image** | The board composited over the live video | `11_output_live_board.png` |
| **Output image — justification** | Shape correction before → after, side by side | `10_shape_correction_side_by_side.png` |
| **Output image — the artefact** | The exported page: ink on white | `12_output_saved_page.png` |

The *pairing* is the argument. `01` is meaningless pixels; `02` is the same
frame carrying a fingertip coordinate and a finger pattern. That contrast is
what earns the "necessity of the input" marks.

**You do not need to know any gestures.** `make_figures.py` puts the instruction
on screen at every step.

---

## Step 1 — Turn on the camera (required, 2 minutes)

Your terminal does not have camera permission yet, so nothing will capture until
you fix this.

1. **System Settings → Privacy & Security → Camera**
2. Turn **on** the toggle for **Terminal** (or iTerm / VS Code — whichever you
   run `python` from).
3. **Quit that app completely** — ⌘Q, not just closing the window — and reopen it.

Then verify:

```bash
cd "/Users/rajnishkumar/Desktop/Christ_University/5_Trimester/Computer_vision/Project "
source .venv/bin/activate
python -c "import cv2; c=cv2.VideoCapture(0); print('camera ok:', c.isOpened()); c.release()"
```

You want `camera ok: True`. If macOS shows a prompt, click **Allow**.
If it still says `False`, you missed the ⌘Q.

---

## Step 2 — Learn the gestures (3 minutes)

Run the app once and press **`H`** for the on-screen cheat-sheet.

```bash
python main.py
```

The five you actually need:

| Hand shape | What it does |
|---|---|
| ☝️ **Index finger only** | **Draw** |
| ✊ **Fist** | **Pause** — stop drawing and move your hand freely |
| ✌️ **Index + Middle** | **Select** a colour (hover a swatch for ~0.4 s) |
| 🖐️ **Open palm** | **Erase** |
| 🤘 **Index + Little, held 2 s** | **Clear** the page |

Practice: raise **one index finger**, move it around — you should see a line.
Make a **fist** — the line stops. That is the whole interaction.

The HUD at the bottom-left always shows your live pattern (e.g. `[0,1,0,0,0]`)
and the action. If a finger is misread, the HUD tells you immediately.

Press **`Q`** to quit.

---

## Step 3 — Capture the figures (10 minutes)

```bash
python make_figures.py
```

It walks you through **12 steps**, with a big instruction panel on screen each
time. Press **SPACE** to capture, **N** to skip, **B** to redo, **Q** to stop.

Two steps capture themselves automatically:

- **Step 8 (safe-hold)** — hold index + little; it fires when the ring is about
  half full. Keep holding until it saves.
- **Step 10 (shape correction)** — draw a rough circle with your index finger,
  then **make a fist**. Both the wobbly original and the corrected shape are
  saved.

**Tips for figures that look good:**

- Sit with a **plain wall behind you** if you can — a busy background makes
  tracking worse and the screenshots messier.
- **Good light on your hand**, ideally facing a window.
- Hold your hand **30–60 cm** from the camera, fingers clearly separated.
- For step 11, **write something readable** — your name, or `a² + b² = c²`.
  A recognisable drawing is far more convincing than a scribble.
- Check the HUD shows the pattern you intended *before* pressing SPACE.

Everything lands in `docs/figures/`, with `FIGURES.md` explaining each file.

> **If your camera genuinely will not work**, run
> `python make_figures.py --synthetic` to generate a complete fallback set with
> no camera. It is clearly watermarked "SYNTHETIC FRAME" — honest, but worth
> fewer marks than real screenshots. Use it only as a last resort.

---

## Step 4 — Refresh the user manual (2 minutes)

The notebook embeds the figures, so re-run it after capturing so your **real**
screenshots appear in it:

```bash
jupyter nbconvert --to notebook --execute --inplace User_Manual.ipynb \
  --ExecutePreprocessor.kernel_name=aircanvas --ExecutePreprocessor.timeout=300
```

Or just open `User_Manual.ipynb` in VS Code / Jupyter, pick the
**"Python (Air Canvas .venv)"** kernel, and **Run All**.

Check it: every cell should run with no red errors, and the figure cells should
show your own screenshots.

---

## Step 5 — Build the zip (1 minute)

```bash
./make_submission.sh
```

This runs the tests, exports the manual to HTML, and writes
**`AirCanvas_Rajnish_2547143.zip`** (~2.5 MB). It excludes `.venv` and caches.
It refuses to build if the tests fail.

---

## Step 6 — Push to GitHub (5 minutes)

```bash
cd "/Users/rajnishkumar/Desktop/Christ_University/5_Trimester/Computer_vision/Project "

git init
git add .
git commit -m "Contactless Air-Canvas: gesture-controlled virtual whiteboard"
```

`.gitignore` already excludes `.venv/`, `outputs/` and caches, so only source
and docs are committed.

Then create the repository:

**With the GitHub CLI** (easiest):

```bash
gh auth login          # first time only
gh repo create air-canvas-virtual-whiteboard --public --source=. --push
```

**Or on the website:** create a new **empty** repo (no README, no .gitignore —
you already have both), then:

```bash
git branch -M main
git remote add origin https://github.com/<your-username>/air-canvas-virtual-whiteboard.git
git push -u origin main
```

> **Before pushing, check `NOTICE.md` is committed.** It credits the MIT-licensed
> code this project reuses. Pushing reused code publicly without its attribution
> is the one thing here that could actually cause you trouble.

---

## What to upload where

| Deliverable | Marks | File to upload |
|---|---|---|
| Project implementation — code | 5 | `AirCanvas_Rajnish_2547143.zip` + GitHub link |
| Input image + output image | 5 | the 5 figures listed at the top |
| User manual — code explanation | 3 | `User_Manual.ipynb` (§2) |
| User manual — input necessity | 3 | `User_Manual.ipynb` (§3) |
| User manual — output + justification | 4 | `User_Manual.ipynb` (§4) |

If they want a single document rather than a notebook, submit
**`docs/User_Manual.html`** (produced by `make_submission.sh`) — it opens in any
browser with all figures and outputs embedded. To get a PDF, open that HTML in a
browser and **Print → Save as PDF**.

---

## Final checklist

- [ ] `camera ok: True`
- [ ] 12 real figures in `docs/figures/` (not watermarked "SYNTHETIC")
- [ ] `python -m pytest tests/ -q` → **69 passed**
- [ ] `User_Manual.ipynb` runs top to bottom with no errors, showing your figures
- [ ] At least one PNG and one PDF in `outputs/` as evidence
- [ ] `AirCanvas_Rajnish_2547143.zip` built
- [ ] Pushed to GitHub, with `NOTICE.md` included
- [ ] Your name and register number appear in `README.md` and the notebook ✓
