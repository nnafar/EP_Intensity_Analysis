# EP Intensity Analysis

A Python pipeline for analysing **electroporation of giant unilamellar vesicles (GUVs)** from Nikon `.nd2` (or TIFF) time-lapse recordings. It tracks each vesicle, measures dye leakage over time, sorts vesicles by what happened to them (ruptured, shrunk, intact, ...), fits release kinetics, and, for actin-containing samples, classifies and follows the actin cortex.

This guide is for **new users**. It explains how to run the pipeline from **VS Code / a terminal** or from **Spyder**. You don't need to read the code to use it.

---

## Contents

1. [What you need](#1-what-you-need)
2. [One-time setup](#2-one-time-setup)
3. [Organise your data](#3-organise-your-data)
4. [Edit `config.py`](#4-edit-configpy)
5. [Running the pipeline](#5-running-the-pipeline)
   - [Option A: VS Code / Terminal](#option-a-vs-code--terminal)
   - [Option B: Spyder](#option-b-spyder)
6. [Drawing GUV circles (interactive selector)](#6-drawing-guv-circles-interactive-selector)
7. [Where the results go](#7-where-the-results-go)
8. [Troubleshooting](#8-troubleshooting)
9. [What each file does](#9-what-each-file-does)
10. [How the per-experiment analysis works](#10-how-the-per-experiment-analysis-works)

---

## The workflow at a glance

```
            ┌───────────────────────────┐
  Step 1    │  interactive_select.py    │  Draw a circle around each GUV
 (per exp.) │  → *_guv_circles.json     │  (once per experiment)
            └─────────────┬─────────────┘
                          ▼
            ┌───────────────────────────┐
  Step 2    │  run_analysis.py          │  One experiment at a time
            │        – or –             │
            │  batch_run.py             │  Every experiment under DATA_ROOT
            └─────────────┬─────────────┘
                          ▼
            ┌───────────────────────────┐
  Step 3    │  run_bulk.py              │  Pooled figures across all
 (optional) │                           │  experiments (bulk statistics)
            └───────────────────────────┘
```

| Step | Script | Run it when | Output |
|---|---|---|---|
| 1 | `interactive_select.py` | Once for each new `.nd2` file | `<experiment>_guv_circles.json` |
| 2a | `run_analysis.py` | To analyse **one** experiment | Per-experiment folder of CSVs, plots and videos |
| 2b | `batch_run.py` | To analyse **many** experiments at once | Same as 2a, for every experiment |
| 3 | `run_bulk.py` | After all experiments are analysed | `Bulk_Analysis_Results/` with pooled figures |

### Quick start: analyse a whole folder

Already set up? Set `DATA_ROOT` at the top of `batch_run.py` to the folder that holds your data, then run these three commands in order:

```bash
python interactive_select.py --all
```

```bash
python batch_run.py --dry-run
```

```bash
python batch_run.py
```

The first opens the circle selector for **every experiment under the folder that doesn't have circles yet**, one after another. Press Enter after each one. The second shows what will run. The third runs everything with no further input. Afterwards, `python run_bulk.py` makes the pooled figures.

---

## 1. What you need

- **Python 3.10 or newer** (3.11 or 3.12 recommended). The [Anaconda](https://www.anaconda.com/download) or [Miniconda](https://docs.conda.io/en/latest/miniconda.html) distribution is the easiest route, especially if you plan to use Spyder.
- **Git** (optional), to download and update the code.
- One of:
  - **VS Code** with the *Python* extension (by Microsoft), or any terminal
  - **Spyder** (comes with Anaconda)
- Your raw data: `.nd2` files from the microscope (or exported TIFF stacks).
- Enough free disk space. The pipeline writes temporary memory-mapped copies of each image stack, plus videos and figures.

---

## 2. One-time setup

### 2.1 Get the code

With Git:

```bash
git clone https://github.com/nnafar/EP_Intensity_Analysis.git
```

```bash
cd EP_Intensity_Analysis
```

Without Git: on GitHub, click **Code → Download ZIP**, unzip it, and remember where you put it (for example `C:\Github\EP_Intensity_Analysis`).

### 2.2 Create a Python environment and install packages

A dedicated environment keeps this project's packages separate from everything else on your computer.

#### Using Anaconda / Miniconda (recommended, works for both VS Code and Spyder)

Open **Anaconda Prompt** (Windows) or a terminal (macOS/Linux):

```bash
conda create -n ep_analysis python=3.11
```

```bash
conda activate ep_analysis
```

```bash
cd C:\Github\EP_Intensity_Analysis
```

```bash
pip install -r requirements.txt
```

If you want to use Spyder in this environment, also install it (or its kernel):

```bash
conda install spyder
```

> **Already have Spyder installed elsewhere?** Instead of installing Spyder again, run `conda install spyder-kernels` in the `ep_analysis` environment. Then in Spyder go to **Tools → Preferences → Python interpreter → Use the following interpreter** and select the `python.exe` inside the `ep_analysis` environment (e.g. `C:\Users\<you>\anaconda3\envs\ep_analysis\python.exe`). Restart Spyder.

#### Using plain Python + venv (VS Code / terminal only)

```bash
python -m venv .venv
```

Activate it. On Windows (PowerShell):

```bash
.venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Then install:

```bash
pip install -r requirements.txt
```

### 2.3 Check the install

```bash
python -c "import numpy, scipy, pandas, matplotlib, seaborn, cv2, nd2, tqdm; print('All packages OK')"
```

If you see `All packages OK`, you're ready.

---

## 3. Organise your data

The pipeline finds and names things from the **folder and file names**, so follow these conventions.

### Folder name: starts with the date

Each data folder should start with a 6-digit `YYMMDD` date:

```
D:\Data\EP\
├── 260331_Trial4_InvE_BranchedCortex_SRB_400V\
│   └── DOPC_BranchedCortex_Experiment2-400V-500us-frame6.nd2
├── 260402_Trial5_Empty_SRB_360V\
│   └── DOPC_Empty_Experiment2-360V-500us-frame5.nd2
└── Outputs\              ← results are written here (skipped when scanning)
```

The date prefix names the output folder. If it's missing, the output folder starts with `000000_`.

### File name: carries the experiment's metadata

```
DOPC_BranchedCortex_Experiment2-400V-500us-frame6.nd2
     └─────┬──────┘             └─┬─┘       └──┬─┘
     population                voltage    pulse frame
```

| Part | Example | Used for |
|---|---|---|
| Population | `Empty`, `Bare`, `BranchedCortex` | Grouping in the bulk figures. If the name contains `Empty`, actin analysis is turned **off** automatically. |
| Voltage | `400V` | Field strength (kV/cm) in the bulk figures |
| Pulse frame | `frame6` | Cross-checks the automatically detected pulse frame |

### Channels

By default the pipeline expects **3-channel** ND2 files in this order (see `config.py`):

| ND2 index | Channel |
|---|---|
| 0 | Actin (640 nm) |
| 1 | Dye (561 nm) |
| 2 | Membrane (488 nm), used for tracking |

If your acquisition uses a different order, change `ND2_CHANNEL_IDX_*` in `config.py` (see below). **Getting this wrong is the most common cause of bad tracking.**

---

## 4. Edit `config.py`

`config.py` holds every setting. Open it in your editor. **For a first run you only need to change the settings in section 1** (at the top of the file):

| Setting | What to put there | Example |
|---|---|---|
| `INPUT_FORMAT` | `'ND2'` or `'TIFF'` | `'ND2'` |
| `DATA_FOLDER` | Folder containing your `.nd2` file | `r"D:\Data\EP\260331_Trial4_..."` |
| `EXPERIMENT_BASE_NAME` | The `.nd2` file name **without** `.nd2` | `"DOPC_BranchedCortex_Experiment2-400V-500us-frame6"` |
| `PARENT_OUTPUT_FOLDER` | Where all results should be stored | `r"D:\Data\EP\Outputs"` |
| `ND2_CHANNEL_IDX_ACTIN/DYE/MEMBRANE` | Channel order of your ND2 files | `0`, `1`, `2` |
| `FRAME_INTERVAL_SCHEDULE` | Time between frames in each phase of the acquisition | see below |
| `MICRONS_PER_PIXEL` | Pixel size of your objective/camera | `0.11` (60x oil) |

> **Windows paths:** keep the `r` in front of the quotes (`r"D:\Data\EP"`). It stops Python from misreading the backslashes.

**Frame timing.** The default schedule matches the standard acquisition (5 pre-pulse frames at 1 s, 17 frames at 0.1 s around the pulse, then 5 s per frame). If you change the acquisition, change this too:

```python
FRAME_INTERVAL_SCHEDULE = [
    (0,  5,  1.0),    # frames 0–4:   1 s apart   (pre-pulse)
    (5,  22, 0.1),    # frames 5–21:  0.1 s apart (pulse window)
    (22, None, 5.0),  # frames 22–end: 5 s apart  (post-pulse)
]
```

Everything else (tracking, background, fitting, actin, plotting) has sensible defaults and is commented in the file. Leave it alone until you know you need to change it.

> **Batch runs don't need `DATA_FOLDER` / `EXPERIMENT_BASE_NAME` edits.** `batch_run.py` sets them for each experiment through environment variables (`EP_DATA_FOLDER`, `EP_EXPERIMENT_BASE_NAME`). For batch runs, set `DATA_ROOT` at the top of `batch_run.py` instead (see below).

---

## 5. Running the pipeline

Always run scripts **from the repository folder** (the folder containing `config.py`). Every script imports `config.py` from the current folder.

### Option A: VS Code / Terminal

**Set up VS Code once:**

1. **File → Open Folder…** and choose the `EP_Intensity_Analysis` folder.
2. Press `Ctrl+Shift+P` (`Cmd+Shift+P` on Mac), type **Python: Select Interpreter**, and choose the `ep_analysis` (conda) or `.venv` environment.
3. Open a terminal with **Terminal → New Terminal**. It opens in the project folder with your environment active (you should see `(ep_analysis)` or `(.venv)` at the start of the prompt).

**Then run each step in the terminal:**

**Step 1: draw circles.** To draw them for **every** experiment under `DATA_ROOT` that doesn't have circles yet, one after another:

```bash
python interactive_select.py --all
```

Or for just **one** experiment, the one set by `DATA_FOLDER` and `EXPERIMENT_BASE_NAME` in `config.py`:

```bash
python interactive_select.py
```

Options for `--all` mode:

| Command | Effect |
|---|---|
| `python interactive_select.py --all --data-root "D:\Data\EP"` | Scan a different folder than `DATA_ROOT` in `batch_run.py` |
| `python interactive_select.py --all --include 400V` | Only experiments whose name matches `400V` |
| `python interactive_select.py --all --exclude 900V` | Skip experiments whose name matches `900V` |
| `python interactive_select.py --all --redo` | Also redraw experiments that already have circles |

**Step 2a: analyse that one experiment:**

```bash
python run_analysis.py
```

> If the circles file doesn't exist yet, `run_analysis.py` opens the selector for you first, so you can skip step 1 for a single experiment.

**Step 2b: analyse many experiments.** First set `DATA_ROOT` at the top of `batch_run.py` to the folder containing all your data folders. Then:

Preview what would run, without changing anything:

```bash
python batch_run.py --dry-run
```

Run every experiment that has a circles file and hasn't been analysed yet:

```bash
python batch_run.py
```

Other useful options:

| Command | Effect |
|---|---|
| `python batch_run.py --force` | Re-run experiments even if results already exist |
| `python batch_run.py --include Branched` | Only experiments whose name matches `Branched` |
| `python batch_run.py --exclude 900V` | Skip experiments whose name matches `900V` |
| `python batch_run.py --data-root "E:\OtherData"` | Scan a different root folder |

> **Command-line flags override the settings block.** With no flags, `batch_run.py` uses the `DRY_RUN`, `FORCE`, `INCLUDE`, `EXCLUDE` values written at the top of the file. Check them before running. `FORCE = True` re-runs everything.

**Step 3: pooled (bulk) analysis**, after all experiments are done:

```bash
python run_bulk.py
```

Choose which stages run by editing the `RUN_*` switches at the top of `run_bulk.py`. `RUN_MONTAGE` needs `MONTAGE_DATA_ROOT` pointing at the raw `.nd2` files, and it's the slowest stage.

> **Tip, running with the ▶ button:** you can also open a script in VS Code and click **Run Python File** (top-right ▶). This runs it with no command-line arguments, the same as Spyder, so the settings blocks at the top of `batch_run.py` / `run_bulk.py` are used.

### Option B: Spyder

**Set up Spyder once:**

1. Make sure Spyder uses the `ep_analysis` environment (see [2.2](#22-create-a-python-environment-and-install-packages)).
2. Set the working directory to the project folder: **Tools → Preferences → Run → Working directory settings → "The directory of the file being executed"**. (Or use the folder icon in the top-right toolbar to change into `EP_Intensity_Analysis`.)
3. **Recommended:** **Run → Configuration per file… → "Execute in a dedicated console"**. This gives each run a fresh Python session. That matters because `config.py` is only read once per session: if you edit it and re-run in the same console, the old values can stick around.
4. **For the circle selector:** the selector opens its own OpenCV window. If it doesn't appear, check behind the Spyder window. Plots from the analysis are saved to disk, so you don't need to change Spyder's graphics backend.

**Then for each step, open the file and press `F5` (Run):**

| Step | Open this file | Before pressing F5 |
|---|---|---|
| 1 (whole folder) | `interactive_select.py` | In its **SPYDER SETTINGS** block set `ALL_EXPERIMENTS = True` (and optionally `DATA_ROOT`, `INCLUDE`, `EXCLUDE`, `REDO`) |
| 1 (one experiment) | `interactive_select.py` | Leave `ALL_EXPERIMENTS = False`; set `DATA_FOLDER` and `EXPERIMENT_BASE_NAME` in `config.py` and **save** it |
| 2a | `run_analysis.py` | Same as above |
| 2b | `batch_run.py` | Edit the **SPYDER SETTINGS** block at the top (`DRY_RUN`, `INCLUDE`, `EXCLUDE`, `FORCE`) and `DATA_ROOT` |
| 3 | `run_bulk.py` | Edit the `RUN_*` switches and `MONTAGE_DATA_ROOT` at the top |

The **SPYDER SETTINGS** block in `batch_run.py` looks like this:

```python
DRY_RUN = False   # True = print the plan and stop. Set False to actually run.
INCLUDE = None    # e.g. "BranchedCortex" or "400V"; None = everything
EXCLUDE = None    # e.g. "900V"; None = exclude nothing
FORCE   = True    # True = re-run experiments that already have outputs.
```

A safe first run: set `DRY_RUN = True`, press F5, read the list of experiments it plans to run, then set `DRY_RUN = False` and press F5 again.

You can also pass command-line flags from Spyder's IPython console:

```python
%runfile C:/Github/EP_Intensity_Analysis/batch_run.py --wdir --args "--dry-run --include Branched"
```

> **Progress bars in Spyder:** `batch_run.py` shows each experiment's progress bar updating in place (`PROGRESS = "live"`). If your console prints hundreds of lines instead, set `PROGRESS = "final"` near the top of `batch_run.py`.

> **Stopping a run:** press `Ctrl+C` in the console, or click the red ■ square. A batch run stops after the experiment it's on, and the summary covers the ones that finished.

---

## 6. Drawing GUV circles (interactive selector)

A window opens showing the first frame of the **membrane** channel. Mark each vesicle you want to analyse:

| Action | Control |
|---|---|
| Draw a circle | **Left-click** one edge of the GUV, then **left-click** the opposite edge |
| Cancel the circle in progress / remove the nearest circle | **Right-click** |
| Confirm and save | **Enter** or **Space** |
| Cancel without saving (in `--all` mode: **skip** this experiment and go to the next) | **Escape** |
| Stop the loop (`--all` mode only) | **Q** |

In `--all` mode, the experiment's name and its position in the list (e.g. `[3/12]`) are shown at the bottom of the image. A summary at the end lists how many were saved, skipped or couldn't be loaded. Skipped experiments and ones you didn't reach are picked up the next time you run `--all`, because only experiments without a circles file are shown.

The circles are saved to:

```
<PARENT_OUTPUT_FOLDER>\<YYMMDD>_<EXPERIMENT_BASE_NAME>\<EXPERIMENT_BASE_NAME>_guv_circles.json
```

Tips:
- Draw circles that sit **on the membrane ring**. They're only a starting guess; the tracker refines them frame by frame.
- Skip vesicles touching the image edge, overlapping a neighbour, or out of focus.
- To redo the circles, delete the `.json` file and run the selector again.
- **`batch_run.py` cannot draw circles for you.** Experiments without a circles file are listed and skipped. Run `python interactive_select.py --all` first. It finds experiments the same way `batch_run.py` does and saves each file where `batch_run.py` looks for it.
- `--all` mode works with `.nd2` input only (`INPUT_FORMAT = 'ND2'`), like `batch_run.py`.

---

## 7. Where the results go

Each experiment gets its own folder under `PARENT_OUTPUT_FOLDER`:

```
D:\Data\EP\Outputs\
├── 260331_DOPC_BranchedCortex_Experiment2-400V-500us-frame6\
│   ├── DOPC_..._guv_circles.json       ← your circles
│   ├── tracking\                       ← track images/videos, fate classification, metrics CSVs
│   ├── masks\                          ← mask overlay video
│   ├── dye\
│   │   ├── fitting\                    ← fit grids, fit_parameters.csv, model_comparison.csv, boxplots
│   │   └── intensity\                  ← normalised traces, endpoint figure, GUV crops
│   └── actin\                          ← cortex plots, traces, radial profiles (non-Empty samples only)
│
└── Bulk_Analysis_Results\              ← written by run_bulk.py
    ├── guv_bulk_summary.csv            ← one row per GUV, size-matched population
    ├── pooled\                         ← figures without the cortex split
    └── ...                             ← released fraction vs voltage, cortex, tau, susceptibility figures
```

Files to look at first after a run:

- **`tracking/<experiment>_ALL_TRACKING.avi`:** check that the circles follow the vesicles.
- **`tracking/*_guv_fate_classification.csv`:** what happened to each GUV (ruptured / shrunk / out-of-frame / intact).
- **`dye/intensity/` normalised traces:** dye retained over time, with t = 0 at the pulse.
- **`dye/fitting/fit_parameters.csv`:** fitted kinetics and quality flags for each GUV.
- **The log file** (`<experiment>_<date>_<time>.log`) in the experiment folder: warnings and QC messages.

---

## 8. Troubleshooting

| Problem | Likely cause / fix |
|---|---|
| `ModuleNotFoundError: No module named 'config'` | You're not running from the project folder. `cd` into it (terminal) or fix the working directory (Spyder, step 2 of Option B). |
| `ModuleNotFoundError: No module named 'nd2'` (or `seaborn`, `tqdm`, `cv2`) | The wrong environment is active, or packages are missing. Activate `ep_analysis` and run `pip install -r requirements.txt`. In Spyder, check the interpreter setting. |
| `ERROR: ND2 file not found` | `DATA_FOLDER` or `EXPERIMENT_BASE_NAME` doesn't match the file on disk. The base name must not include `.nd2`. |
| `DATA_ROOT does not exist` | Set `DATA_ROOT` at the top of `batch_run.py` (or pass `--data-root`). |
| Batch run says experiments *"have no GUV circles JSON and CANNOT be batched"* | Run `python interactive_select.py --all`. It opens only those experiments. |
| Batch run says *"already analysed"* and skips everything | Results already exist. Use `--force` (or `FORCE = True`) to redo them. |
| Tracking follows nothing / every GUV "ruptures" at frame 0–1 | Probably the wrong channel order. Check `ND2_CHANNEL_IDX_*` in `config.py`. The startup check (`VALIDATE_CHANNEL_ASSIGNMENT = True`) warns about this. |
| Selector window doesn't appear | It may be behind other windows. In Spyder, use a dedicated console. On a remote server without a display, the selector can't run; draw circles on a local machine and copy the `.json` over. |
| Edited `config.py` but nothing changed (Spyder) | Spyder kept the old config loaded. Restart the console (**Consoles → Restart kernel**) or use "Execute in a dedicated console". |
| `[QC:SYNC_EXIT] FAIL` in the batch summary | Every vesicle disappeared at the same moment (focus drift or a stage bump, not real rupture). Watch the ALL_TRACKING video. If the GUVs are intact afterwards, add the last good frame to `FRAME_TRUNCATION` in `config.py` and re-run. |
| `[QC:PREPULSE_EXIT]` lines | Some vesicles were lost before the pulse and are excluded. A circle may have been placed on something that wasn't a vesicle. |
| Run is slow or uses a lot of memory | Reduce `N_WORKERS` at the bottom of `config.py`, or turn off videos (`EXPORT_CONSOLIDATED_TRACK_VIDEO`, `EXPORT_CONSOLIDATED_MASK_VIDEO`). |
| "Permission denied" / file locked on Windows | Close any video or CSV from a previous run that's open in another program, then re-run. |

---

## 9. What each file does

**Scripts you run**

| File | Purpose |
|---|---|
| `interactive_select.py` | Draw starting circles around each GUV. Saves the circles JSON. `--all` loops over every experiment under a folder that has none yet. |
| `run_analysis.py` | Full analysis of **one** experiment (tracking → background → pulse detection → fates → normalisation → fitting → export). |
| `batch_run.py` | Runs `run_analysis.py` on every `.nd2` under `DATA_ROOT`, one subprocess per experiment, with a QC summary at the end. |
| `run_bulk.py` | Post-batch pooled analysis: runs the bulk intensity, cortex, tau, montage and susceptibility stages below. |

**Configuration**

| File | Purpose |
|---|---|
| `config.py` | Every setting: paths, channels, frame timing, tracking, fitting, actin, plotting. |
| `palette.py` | Shared figure colours. |

**Modules used by the scripts above** (you normally don't run these directly)

| File | Purpose |
|---|---|
| `guv_analysis_utils.py` | Core image-analysis and fitting functions. |
| `process.py` | Pools per-experiment CSVs into `guv_bulk_summary.csv`; size-matching, cortex split, released-fraction figures. Exclusion list: `EXCLUDE_EXPERIMENTS`. |
| `cortex_montage.py` | Actin cortex breakdown figures and image montages (montages need the raw `.nd2`s). |
| `tau_identifiability_report.py` | Explains why τ can or can't be reported for each GUV. |
| `susceptibility.py` | Size-matched comparison of Bare vs Branched (cortex / lumenal-only) populations against field strength. |
| `sync_exit_qc_patch.py` | Reference copy of the synchronised-exit QC patch (already merged; not run). |
| `Original/Original_code.py` | The original prototype script, kept for reference. |
| `tests/` | Unit tests. Out of date: they test functions that have since been renamed or removed, so they currently fail. |

---

## 10. How the per-experiment analysis works

What `run_analysis.py` does, step by step:

### 1. Setup and validation

Reads config.py, checks parameter ranges, and resolves channel roles. Channel indices raise if missing rather than defaulting — the old fallbacks pointed actin at your membrane channel and the selector at your actin channel.

### 2. Load GUV positions

Loads guv_circles.json, or launches the interactive selector if it's absent.

### 3. Load image stacks

Opens the ND2, extracts the three channels into memory-mapped stacks, builds the timestamp array from FRAME_INTERVAL_SCHEDULE (1 s pre-pulse → 0.1 s fast window → 5 s tail). Optionally checks empirically that the channel labelled "membrane" really is the one with ring structure.

### 4. Track each GUV (parallel)

Per frame, per vesicle: ring-score grid search for the centre, ellipse fit for the boundary, radius clamped to ±20% change per frame. Builds three masks — interior, membrane ring, background annulus. Records a provisional lumen mean and background. Radius stays float now (was integer pixels).

### 5. Recompute background properly

For every GUV and frame, from the annulus:

Level = 15th percentile
σ = spread between the p15 and p40 quantiles, on unblurred pixels — both sit in the dark part of the distribution so the bright tail never enters
Crowding check: how far the annulus median sits above the quantile anchor

This runs before pulse detection so the same background feeds everything downstream.

### 6. Detect the pulse frame

From the time-normalised derivative dI/dt within the fast-acquisition window, cross-checked against the frameN filename tag.

### 7. Classify vesicle fates

Ruptured / shrunk (≥15% radius loss) / out-of-frame / intact, from ring-score collapse and radius trajectory.

### 8. Normalise

I_retained(t) = (I_bg,t − I_dye,t) / (I_bg,t − I_dye,0), with I_dye,0 the mean of the 5 pre-pulse frames.

A frame is blanked only if the denominator falls below 5× the standard error of the background estimate (≈0.058σ at n≈700 pixels) — not per-pixel σ, which is ~17× larger and blanked almost everything. Writes dye_qc.csv with sep0/σ for every GUV including any the filter would reject.

### 9. Fit

For each GUV, both models with 6 seeded multi-starts:

1EXP: Iinf + A·exp(−t/τ)
2EXP: Iinf + a₁·exp(−t/τ₁) + a₂·exp(−t/τ₂)

with A, a ≥ 0 and Iinf ∈ [0, 1.2]. Those bounds make 1EXP a strict subset of 2EXP, so RSS_2EXP ≤ RSS_1EXP holds by construction — asserted before any AICc is computed. Drift term off.

Then the four flags: is_responding, tau_identifiable, has_step, radius_growth_flag. Model-free descriptors (t50_s with left-censoring flag, frac_remaining_*, initial_rate_per_s) computed for every GUV regardless.

### 10. Export

fit_parameters.csv, model_comparison.csv, normalized_curves.csv (with pre-pulse frames at negative time), dye_qc.csv, background_diagnostics.csv, the summary plot, the fits grid, and boxplots of Iinf/A/τ for identifiable fits only.