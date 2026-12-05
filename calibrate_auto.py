"""Guided calibration: record your real hand, then tune the thresholds to it.

    python calibrate_auto.py

Walks through a few hand poses, four seconds each, with a countdown. It records
what YOUR hand actually measures, then works out the thresholds that separate
"finger up" from "finger down" best for you, and offers to write them into
rules.json.

Why this exists: the finger tests use ratios of distances, and the right cut-off
genuinely differs between hands, camera angles and how far away you sit. Shipping
one constant and hoping is how gesture systems end up feeling broken. Measuring
takes thirty seconds and removes the guesswork.

Raw landmarks are also saved to docs/calibration_data.npz, so the detection
logic itself can be re-examined against real data rather than assumptions.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from aircanvas.hand import (DEFAULTS, INDEX_MCP, PINKY_MCP,  # noqa: E402
                            THUMB_TIP, WRIST, FINGER_NAMES)

WINDOW = "Calibration - Air Canvas"

# (label, ground-truth pattern, what to do)
POSES = (
    ("FIST", (0, 0, 0, 0, 0),
     "Make a FIST. All fingers curled, thumb tucked against your fingers."),
    ("INDEX ONLY", (0, 1, 0, 0, 0),
     "INDEX FINGER pointing UP. Everything else curled tight."),
    ("INDEX + MIDDLE", (0, 1, 1, 0, 0),
     "INDEX + MIDDLE up, like a peace sign. Ring, little and thumb curled."),
    ("OPEN PALM", (1, 1, 1, 1, 1),
     "OPEN PALM. All five fingers straight and SPREAD APART, palm flat "
     "towards the camera."),
    ("THUMB ONLY", (1, 0, 0, 0, 0),
     "THUMBS UP. Thumb out to the side, all four fingers curled."),
    ("LITTLE ONLY", (0, 0, 0, 0, 1),
     "LITTLE FINGER only, like a pinky promise. Everything else curled."),
    ("INDEX + LITTLE", (0, 1, 0, 0, 1),
     "INDEX + LITTLE up (a 'rock on' sign). Middle and ring curled."),
)

COUNTDOWN = 2.5        # seconds of 'get ready' before each pose records
RECORD = 3.0           # seconds of recording per pose
NEED = 12              # minimum good frames before a pose counts


def panel(frame, title, instruction, sub, colour=(90, 230, 140)):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 170), (w, h), (16, 18, 24), -1)
    cv2.addWeighted(overlay, 0.9, frame, 0.1, 0, frame)
    cv2.putText(frame, title, (26, h - 128), cv2.FONT_HERSHEY_DUPLEX, 0.95,
                colour, 2, cv2.LINE_AA)
    words, line, y = instruction.split(), "", h - 92
    for word in words:
        trial = f"{line} {word}".strip()
        if cv2.getTextSize(trial, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 1)[0][0] > w - 60:
            cv2.putText(frame, line, (26, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                        (238, 238, 242), 1, cv2.LINE_AA)
            y += 28
            line = word
        else:
            line = trial
    if line:
        cv2.putText(frame, line, (26, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                    (238, 238, 242), 1, cv2.LINE_AA)
    cv2.putText(frame, sub, (26, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                (255, 205, 110), 1, cv2.LINE_AA)


def draw_skeleton(frame, pts):
    bones = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(0,9),(9,10),
             (10,11),(11,12),(0,13),(13,14),(14,15),(15,16),(0,17),(17,18),
             (18,19),(19,20),(5,9),(9,13),(13,17)]
    p = pts.astype(int)
    for a, b in bones:
        cv2.line(frame, tuple(p[a]), tuple(p[b]), (120, 120, 130), 2, cv2.LINE_AA)
    for q in p:
        cv2.circle(frame, tuple(q), 4, (120, 200, 255), -1, cv2.LINE_AA)


def ratios_from(pts: np.ndarray) -> np.ndarray:
    """The five measurements the detector thresholds, for one frame."""
    wrist = pts[WRIST]
    out = []
    span = float(np.linalg.norm(pts[INDEX_MCP] - pts[PINKY_MCP]))
    out.append(float(np.linalg.norm(pts[THUMB_TIP] - pts[PINKY_MCP])) / span
               if span > 1e-6 else 0.0)
    for tip, joint in ((8, 6), (12, 10), (16, 14), (20, 18)):
        d_joint = float(np.linalg.norm(pts[joint] - wrist))
        out.append(float(np.linalg.norm(pts[tip] - wrist)) / d_joint
                   if d_joint > 1e-6 else 0.0)
    return np.asarray(out)


def best_threshold(up_vals, down_vals):
    """The cut-off that misclassifies fewest samples, and that error rate."""
    if not len(up_vals) or not len(down_vals):
        return None, None
    candidates = np.unique(np.concatenate([up_vals, down_vals]))
    mids = (candidates[:-1] + candidates[1:]) / 2 if len(candidates) > 1 else candidates
    best, best_err = None, 1e9
    for t in mids:
        err = (np.sum(up_vals <= t) + np.sum(down_vals > t)) / (
            len(up_vals) + len(down_vals))
        if err < best_err:
            best, best_err = float(t), float(err)
    return best, best_err


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Calibrate finger detection to your hand.")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--model-complexity", type=int, choices=[0, 1], default=1,
                    help="1 = the accurate landmark model (default here)")
    args = ap.parse_args(argv)

    import mediapipe as mp
    hands = mp.solutions.hands.Hands(
        static_image_mode=False, max_num_hands=1,
        model_complexity=args.model_complexity,
        min_detection_confidence=0.5, min_tracking_confidence=0.5)

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        print("ERROR: could not open the camera.", file=sys.stderr)
        return 2

    print("\nCalibration: hold each pose while the bar fills. Q to abort.\n")

    records: list[tuple[str, tuple, np.ndarray, np.ndarray]] = []
    raw_dump: dict[str, np.ndarray] = {}
    aborted = False

    for pose_i, (label, truth, instruction) in enumerate(POSES):
        phase_start = time.time()
        samples: list[np.ndarray] = []
        raw: list[np.ndarray] = []
        recording = False

        while True:
            ok, frame = cap.read()
            if not ok:
                print("ERROR: lost the camera.", file=sys.stderr)
                aborted = True
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            pts = None
            if res.multi_hand_landmarks:
                lm = res.multi_hand_landmarks[0]
                pts = np.array([[p.x * w, p.y * h] for p in lm.landmark])
                draw_skeleton(frame, pts)

            elapsed = time.time() - phase_start
            if not recording:
                left = COUNTDOWN - elapsed
                if left <= 0:
                    recording = True
                    phase_start = time.time()
                    continue
                panel(frame, f"{pose_i+1}/{len(POSES)}  {label}", instruction,
                      f"get ready...  {left:.0f}", (255, 205, 110))
            else:
                left = RECORD - elapsed
                if pts is not None:
                    samples.append(ratios_from(pts))
                    raw.append(np.array([[p.x, p.y, p.z]
                                         for p in res.multi_hand_landmarks[0].landmark]))
                got = len(samples)
                bar_w = int((w - 52) * min(1.0, elapsed / RECORD))
                cv2.rectangle(frame, (26, h - 186), (26 + bar_w, h - 176),
                              (90, 230, 140), -1)
                panel(frame, f"{pose_i+1}/{len(POSES)}  {label}  - HOLD",
                      instruction,
                      f"recording... {got} good frames"
                      + ("" if pts is not None else "   << HAND NOT SEEN"),
                      (90, 230, 140) if pts is not None else (80, 80, 250))
                if left <= 0:
                    if got >= NEED:
                        break
                    phase_start = time.time() - RECORD + 1.5   # give a bit longer
                    panel(frame, label, "Keep your hand in view!", "retrying")

            cv2.imshow(WINDOW, frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                aborted = True
                break

        if aborted:
            break
        arr = np.asarray(samples)
        records.append((label, truth, arr, np.asarray(raw)))
        raw_dump[f"{label}_landmarks"] = np.asarray(raw)
        raw_dump[f"{label}_truth"] = np.asarray(truth)
        print(f"  {label:16s} {len(arr):3d} frames   "
              f"median ratios: " + "  ".join(f"{v:5.2f}" for v in np.median(arr, axis=0)))

    cap.release()
    hands.close()
    cv2.destroyAllWindows()

    if aborted or not records:
        print("\nCalibration aborted - nothing was changed.")
        return 1

    # ---- work out the thresholds --------------------------------------
    out = HERE / "docs" / "calibration_data.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **raw_dump)
    print(f"\nRaw landmarks saved to {out.relative_to(HERE)}")

    print("\n" + "=" * 66)
    print("RESULTS")
    print("=" * 66)

    per_finger = {}
    for i, finger in enumerate(FINGER_NAMES):
        up, down = [], []
        for _label, truth, arr, _raw in records:
            if not len(arr):
                continue
            (up if truth[i] else down).extend(arr[:, i].tolist())
        up, down = np.asarray(up), np.asarray(down)
        t, err = best_threshold(up, down)
        per_finger[finger] = (t, err, up, down)
        if t is None:
            print(f"  {finger:7s} not enough data")
            continue
        print(f"  {finger:7s} down: {np.median(down):5.2f} "
              f"(max {down.max():5.2f})   up: {np.median(up):5.2f} "
              f"(min {up.min():5.2f})   -> threshold {t:5.2f}, "
              f"errors {err:.0%}")

    thumb_t = per_finger["Thumb"][0]
    four = [per_finger[f][0] for f in FINGER_NAMES[1:] if per_finger[f][0]]
    ext_t = float(np.mean(four)) if four else DEFAULTS["extension_ratio"]

    print("\n" + "-" * 66)
    print(f"  recommended thumb_ratio      : {thumb_t:.2f}   "
          f"(currently {DEFAULTS['thumb_ratio']:.2f})")
    print(f"  recommended extension_ratio  : {ext_t:.2f}   "
          f"(currently {DEFAULTS['extension_ratio']:.2f})")
    print("-" * 66)

    worst = max((per_finger[f][1] or 0, f) for f in FINGER_NAMES)
    if worst[0] > 0.15:
        print(f"\n  NOTE: '{worst[1]}' still misreads {worst[0]:.0%} of the time "
              f"even at its best threshold.\n"
              f"  That finger is hard to read on your hand at this distance. "
              f"Consider\n  binding actions away from patterns that depend on it "
              f"in rules.json.")

    # ---- write them in -------------------------------------------------
    rules_path = HERE / "rules.json"
    data = json.loads(rules_path.read_text(encoding="utf-8"))
    tuning = data.setdefault("tuning", {})
    before = dict(tuning)
    if thumb_t:
        tuning["thumb_ratio"] = round(float(thumb_t), 3)
    tuning["extension_ratio"] = round(float(ext_t), 3)
    rules_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote the new values into {rules_path.name}:")
    for k in ("thumb_ratio", "extension_ratio"):
        print(f"    {k}: {before.get(k)}  ->  {tuning[k]}")
    print("\nRun  python main.py  and check the HUD reads your gestures correctly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
