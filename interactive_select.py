#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
======================================================
--- GUV CIRCLE SELECTOR ---
======================================================
Interactive tool for defining GUV starting positions.

Usage (standalone, one experiment from config.py):
    python interactive_select.py

Usage (every experiment under a folder that has no circles yet):
    python interactive_select.py --all
    python interactive_select.py --all --data-root "D:/Data/EP"
    python interactive_select.py --all --include 400V --exclude 900V
    python interactive_select.py --all --redo      # redraw existing ones too

  Experiments are found exactly as batch_run.py finds them (every .nd2
  under DATA_ROOT), and each JSON is written where batch_run.py looks for
  it, so after this a plain `python batch_run.py` runs everything.
  In --all mode, Escape skips the current experiment and Q stops the loop.

In Spyder: set the SPYDER SETTINGS block below and press F5.

Usage (from run_analysis.py):
    from interactive_select import run_selector
    circles = run_selector(roi_frame, save_path)

Controls:
    Left-drag  →  Draw a new circle (centre = click point, edge = release)
    Right-click →  Remove the nearest circle
    Enter / Space  →  Confirm and save
    Escape  →  Cancel (returns empty list); in --all mode, skip experiment
    Q       →  (--all mode only) stop, leaving remaining experiments undone

Output:
    JSON file at config.CIRCLES_JSON_PATH, e.g.:
    [
        {"id": 1, "x": 1048, "y": 2181, "r": 119},
        {"id": 2, "x":  450, "y":  780, "r":  62}
    ]
"""

import cv2
import numpy as np
import json
import os
import glob
import sys
from natsort import natsorted


# ── Display constants ───────────────────────────────────────────────────────
DISPLAY_MAX_PX  = 1200   # Longest edge of the display window (pixels)
WIN_TITLE       = "GUV Selector  |  Drag=Draw  RClick=Remove  Enter=Confirm  Esc=Cancel"
COLOR_CONFIRMED = (0, 220, 0)     # Green  – confirmed circles
COLOR_LIVE      = (0, 220, 255)   # Yellow – circle being drawn
COLOR_TEXT      = (255, 255, 255) # White  – labels
COLOR_INSTRUCT  = (0, 255, 255)   # Cyan   – instructions

# ── SPYDER SETTINGS ─────────────────────────────────────────────────────────
# Used when the script is run with no command-line arguments (F5 in Spyder,
# or the Run button in VS Code). Command-line flags override them.
ALL_EXPERIMENTS = False  # True = loop over every experiment under DATA_ROOT
DATA_ROOT       = None   # None = use DATA_ROOT from batch_run.py
INCLUDE         = None   # e.g. "400V"; None = everything
EXCLUDE         = None   # e.g. "900V"; None = exclude nothing
REDO            = False  # True = also redraw experiments that have circles


class SelectorQuit(Exception):
    """Raised by run_selector(allow_quit=True) when the user presses Q."""


INSTRUCTIONS = [
    "Left-click 1: select first edge",
    "Left-click 2: select opposite edge",
    "Right-click : cancel drawing or remove nearest",
    "Enter / Space : confirm",
    "Escape : cancel",
]


class _CircleSelector:
    """
    Internal OpenCV mouse-event handler.
    Stores circles in *display* pixel coordinates; converts to *original*
    image coordinates only at the end via get_circles_original().
    """

    def __init__(self, display_image: np.ndarray, scale: float,
                 label: str | None = None, instructions: list[str] | None = None):
        self.base   = display_image          # BGR 8-bit, already scaled
        self.scale  = scale                  # original → display factor
        self.label  = label                  # e.g. "[3/12] experiment name"
        self.instructions = instructions or INSTRUCTIONS
        self._confirmed: list[tuple] = []    # (cx, cy, r) in display coords
        self._live:  tuple | None = None
        self._edge_point: tuple | None = None  # Stores the first click

    # ── Mouse callback ──────────────────────────────────────────────────────

    def mouse_cb(self, event, x, y, flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if self._edge_point is None:
                # First click sets the starting edge
                self._edge_point = (x, y)
                self._live = (x, y, 0)
            else:
                # Second click finishes the circle
                cx = int((self._edge_point[0] + x) / 2)
                cy = int((self._edge_point[1] + y) / 2)
                r = int(np.hypot(x - self._edge_point[0], y - self._edge_point[1]) / 2)
                if r > 4:
                    self._confirmed.append((cx, cy, r))
                
                self._edge_point = None
                self._live = None

        elif event == cv2.EVENT_MOUSEMOVE:
            # Update live preview between first and second clicks
            if self._edge_point is not None:
                cx = int((self._edge_point[0] + x) / 2)
                cy = int((self._edge_point[1] + y) / 2)
                r = int(np.hypot(x - self._edge_point[0], y - self._edge_point[1]) / 2)
                self._live = (cx, cy, r)

        elif event == cv2.EVENT_RBUTTONDOWN:
            if self._edge_point is not None:
                # Cancel the active draw operation
                self._edge_point = None
                self._live = None
            elif self._confirmed:
                # Remove the nearest confirmed circle
                dists = [np.hypot(cx - x, cy - y) for cx, cy, _ in self._confirmed]
                self._confirmed.pop(int(np.argmin(dists)))

    # ── Rendering ───────────────────────────────────────────────────────────

    def render(self) -> np.ndarray:
        canvas = self.base.copy()

        # Instruction panel
        for i, line in enumerate(self.instructions):
            cv2.putText(canvas, line, (10, 22 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                        COLOR_INSTRUCT, 1, cv2.LINE_AA)

        # Confirmed circles
        for idx, (cx, cy, cr) in enumerate(self._confirmed):
            cv2.circle(canvas, (cx, cy), cr, COLOR_CONFIRMED, 2, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), 3,  COLOR_CONFIRMED, -1)
            cv2.putText(canvas, str(idx + 1), (cx + cr + 4, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        COLOR_CONFIRMED, 1, cv2.LINE_AA)

        # Live circle and active edge point
        if self._edge_point is not None:
            cv2.circle(canvas, self._edge_point, 3, COLOR_LIVE, -1)
            
        if self._live and self._live[2] > 0:
            cx, cy, cr = self._live
            cv2.circle(canvas, (cx, cy), cr, COLOR_LIVE, 1, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), 3,  COLOR_LIVE, -1)

        # Counter (and which experiment this is, in --all mode)
        h = canvas.shape[0]
        cv2.putText(canvas, f"GUVs selected: {len(self._confirmed)}",
                    (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, COLOR_TEXT, 1, cv2.LINE_AA)
        if self.label:
            cv2.putText(canvas, self.label, (10, h - 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        COLOR_INSTRUCT, 1, cv2.LINE_AA)
        return canvas

    # ── Output ──────────────────────────────────────────────────────────────

    def get_circles_original(self) -> list[dict]:
        """Convert display-space circles back to original image coordinates."""
        out = []
        for i, (cx, cy, cr) in enumerate(self._confirmed):
            out.append({
                "id": i + 1,
                "x":  int(round(cx / self.scale)),
                "y":  int(round(cy / self.scale)),
                "r":  int(round(cr / self.scale)),
            })
        return out


# ── Public API ──────────────────────────────────────────────────────────────

def run_selector(roi_frame: np.ndarray, save_path: str,
                 label: str | None = None,
                 allow_quit: bool = False) -> list[dict]:
    """
    Open an interactive window, let the user draw circles, and save them.

    Parameters
    ----------
    roi_frame : np.ndarray
        First ROI frame (any bit-depth, greyscale).
    save_path : str
        Path where the resulting JSON file should be written.
    label : str, optional
        Text drawn on the image, e.g. which experiment is being shown.
    allow_quit : bool
        If True, pressing Q raises SelectorQuit (used by --all mode).

    Returns
    -------
    list[dict]
        List of {"id", "x", "y", "r"} dicts in original image coordinates.
        Returns [] if the user pressed Escape.
    """
    # ── Convert to 8-bit BGR for display ────────────────────────────────────
    # Clip extreme bright/dark pixels to boost the contrast of the dim structures
    p_low, p_high = np.percentile(roi_frame, (1, 99.5))
    clipped_frame = np.clip(roi_frame, p_low, p_high)
    
    img_8u = cv2.normalize(clipped_frame, None, 0, 255,
                           cv2.NORM_MINMAX, cv2.CV_8U).astype(np.uint8)
    if img_8u.ndim == 2:
        img_bgr = cv2.cvtColor(img_8u, cv2.COLOR_GRAY2BGR)
    else:
        img_bgr = img_8u

    h_orig, w_orig = img_bgr.shape[:2]

    # ── Scale down if necessary ──────────────────────────────────────────────
    scale = min(DISPLAY_MAX_PX / max(h_orig, w_orig), 1.0)
    dw = int(w_orig * scale)
    dh = int(h_orig * scale)
    display_base = cv2.resize(img_bgr, (dw, dh), interpolation=cv2.INTER_AREA)

    instructions = INSTRUCTIONS
    if allow_quit:
        instructions = [("Escape : skip this experiment" if l.startswith("Escape")
                         else l) for l in INSTRUCTIONS] + ["Q : quit (stop the loop)"]
    selector = _CircleSelector(display_base, scale, label=label,
                               instructions=instructions)

    cv2.namedWindow(WIN_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_TITLE, dw, dh)
    cv2.setMouseCallback(WIN_TITLE, selector.mouse_cb)

    while True:
        cv2.imshow(WIN_TITLE, selector.render())
        key = cv2.waitKey(20) & 0xFF

        if key in (13, 32):          # Enter or Space → confirm
            break
        elif key == 27:              # Escape → cancel
            selector._confirmed.clear()
            break
        elif allow_quit and key in (ord('q'), ord('Q')):
            cv2.destroyAllWindows()
            raise SelectorQuit()

    cv2.destroyAllWindows()

    circles = selector.get_circles_original()

    if circles:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(circles, f, indent=2)
        print(f"[CircleSelector] Saved {len(circles)} circle(s) → {save_path}")
    else:
        print("[CircleSelector] No circles saved (cancelled or empty).")

    return circles


def load_circles(path: str) -> list[dict]:
    """Load previously saved circle definitions from a JSON file."""
    with open(path) as f:
        return json.load(f)


# ── Loading the first frame ─────────────────────────────────────────────────

def load_first_frame(data_folder: str, base_name: str) -> np.ndarray:
    """First frame of the MEMBRANE channel for one experiment.

    Paths are passed explicitly (rather than read from config) so the same
    function serves the single-experiment and --all modes.
    """
    import config as cfg
    input_format = getattr(cfg, 'INPUT_FORMAT', 'TIFF').upper()

    if input_format == 'ND2':
        import nd2
        nd2_path = os.path.join(data_folder, f"{base_name}.nd2")
        if not os.path.exists(nd2_path):
            raise FileNotFoundError(f"ND2 file not found: {nd2_path}")
        # NO getattr DEFAULT HERE. A fallback of 0 silently selects the
        # ACTIN channel, which for an Empty (no-cortex) sample is featureless
        # noise -- you would draw circles on nothing and the run would fail
        # later as though tracking were bad. validate_channel_config() raises
        # if the index is missing or the roles collide.
        import guv_analysis_utils as _utils
        _utils.validate_channel_config()
        with nd2.ND2File(nd2_path) as f:
            idx_mem = cfg.ND2_CHANNEL_IDX_MEMBRANE
            data = f.asarray()
            frame = data[0, idx_mem, :, :] if data.ndim == 4 else data[0, :, :]
        print(f"Opening selector on ND2: {nd2_path}")
    else:
        roi_pattern = os.path.join(data_folder, cfg.ROI_CHANNEL_PREFIX + base_name + cfg.TIF_SUFFIX)
        roi_files = natsorted(glob.glob(roi_pattern))
        if not roi_files:
            raise FileNotFoundError(f"No ROI files found matching: {roi_pattern}")
        frame = cv2.imread(roi_files[0], cv2.IMREAD_ANYDEPTH | cv2.IMREAD_GRAYSCALE)
        print(f"Opening selector on: {roi_files[0]}")

    if frame is None:
        raise RuntimeError("Could not load first ROI frame.")
    return frame


def _print_circles(circles: list[dict]):
    print(f"\nSelected {len(circles)} GUV(s):")
    for c in circles:
        print(f"  GUV {c['id']:2d}  centre=({c['x']}, {c['y']})  r={c['r']} px")


# ── Standalone entry points ─────────────────────────────────────────────────

def _main_single():
    """One experiment: the one named in config.py."""
    import config as cfg

    save_path = cfg.CIRCLES_JSON_PATH
    base_name = os.path.splitext(getattr(cfg, 'ND2_FILE_NAME',
                                         f"{cfg.EXPERIMENT_BASE_NAME}.nd2"))[0] \
        if getattr(cfg, 'INPUT_FORMAT', 'TIFF').upper() == 'ND2' \
        else cfg.EXPERIMENT_BASE_NAME
    try:
        frame = load_first_frame(cfg.DATA_FOLDER, base_name)
    except Exception as e:
        sys.exit(f"ERROR: {e}")

    print(f"Will save to: {save_path}")
    _print_circles(run_selector(frame, save_path))


def _main_all(data_root=None, include=None, exclude=None, redo=False):
    """Every experiment under data_root, in the same order batch_run.py uses."""
    import re
    import config as cfg
    import batch_run

    if getattr(cfg, 'INPUT_FORMAT', 'TIFF').upper() != 'ND2':
        sys.exit("ERROR: --all mode finds experiments by their .nd2 files, "
                 "so it needs INPUT_FORMAT = 'ND2' in config.py. For TIFF "
                 "input, run the selector once per experiment instead.")

    data_root = data_root or batch_run.DATA_ROOT
    experiments = batch_run.discover_experiments(data_root)
    if include:
        pat = re.compile(include, re.IGNORECASE)
        experiments = [e for e in experiments if pat.search(e[1])]
    if exclude:
        pat = re.compile(exclude, re.IGNORECASE)
        experiments = [e for e in experiments if not pat.search(e[1])]

    todo, have = [], 0
    for data_folder, base_name in experiments:
        if batch_run.circles_json_for(data_folder, base_name).exists() and not redo:
            have += 1
        else:
            todo.append((data_folder, base_name))

    print(f"\nFound {len(experiments)} ND2 file(s) under {data_root}")
    if have:
        print(f"  {have} already have circles (use --redo to redraw them)")
    print(f"  {len(todo)} to draw\n")
    if not todo:
        print("Nothing to do. Run batch_run.py next.")
        return

    print("Controls: Enter/Space = save and go to the next experiment, "
          "Escape = skip it, Q = stop.\n")

    saved, skipped, failed = [], [], []
    for idx, (data_folder, base_name) in enumerate(todo, start=1):
        save_path = str(batch_run.circles_json_for(data_folder, base_name))
        print(f"{'=' * 70}\n[{idx}/{len(todo)}] {base_name}\n{'=' * 70}")
        try:
            frame = load_first_frame(data_folder, base_name)
        except Exception as e:
            print(f"  could not load: {e}")
            failed.append(base_name)
            continue
        print(f"Will save to: {save_path}")
        try:
            circles = run_selector(frame, save_path,
                                   label=f"[{idx}/{len(todo)}] {base_name}",
                                   allow_quit=True)
        except SelectorQuit:
            print("Stopped by user.")
            break
        if circles:
            _print_circles(circles)
            saved.append(base_name)
        else:
            skipped.append(base_name)
        print()

    remaining = len(todo) - len(saved) - len(skipped) - len(failed)
    print(f"\n{'=' * 70}\nSummary\n{'=' * 70}")
    print(f"  {len(saved)} saved, {len(skipped)} skipped, "
          f"{len(failed)} could not be loaded, {remaining} not reached.")
    for name in failed:
        print(f"    load failed: {name}")
    if skipped or remaining:
        print("  Run this again to pick up the ones left over.")
    if saved:
        print("\nNext: python batch_run.py --dry-run   (then without --dry-run)")


def _main():
    import argparse
    ap = argparse.ArgumentParser(
        description="Draw GUV starting circles for one experiment (config.py) "
                    "or, with --all, for every experiment under a folder.")
    ap.add_argument("--all", action="store_true",
                    help="loop over every .nd2 under the data root that has "
                         "no circles JSON yet")
    ap.add_argument("--data-root", default=None,
                    help="folder to scan (default: DATA_ROOT in batch_run.py)")
    ap.add_argument("--include", default=None,
                    help="only experiments whose name matches this regex")
    ap.add_argument("--exclude", default=None,
                    help="skip experiments whose name matches this regex")
    ap.add_argument("--redo", action="store_true",
                    help="also redraw experiments that already have circles")

    argv = sys.argv[1:]
    if not argv:  # F5 in Spyder / Run button: use the settings block
        if ALL_EXPERIMENTS:
            argv.append("--all")
        if DATA_ROOT:
            argv += ["--data-root", DATA_ROOT]
        if INCLUDE:
            argv += ["--include", INCLUDE]
        if EXCLUDE:
            argv += ["--exclude", EXCLUDE]
        if REDO:
            argv.append("--redo")
    args = ap.parse_args(argv)

    if args.all:
        _main_all(args.data_root, args.include, args.exclude, args.redo)
    else:
        if args.data_root or args.include or args.exclude or args.redo:
            print("Note: --data-root/--include/--exclude/--redo only apply "
                  "with --all; using the experiment set in config.py.")
        _main_single()


if __name__ == "__main__":
    _main()
