"""
p1_2_post_processing.py  (modified for Assignment 03: 3D Motion Data Post-Processing)

Pipeline per .npz file in data/raw_keypoints/
  raw  ──(provided)──────────────────────────────▶ *_target.npy / *_target.csv
  raw  ──(A)(B)(C)(D)(E) = enhanced pipeline ────▶ *_enhanced.npy / *_enhanced.csv

  [PROVIDED] create_height_corrected_target : snap the lowest toe to y=0 every frame, clamp y<0
  [NEW] A. load_raw_keypoints_full     : keep the real timeline, fill missing frames by interpolation
  [NEW] B. fix_left_right_swaps        : detect & undo frames where MediaPipe exchanges the two legs
  [NEW] C. remove_outliers + smooth    : Hampel-style spike removal, then Savitzky-Golay smoothing
  [NEW] D. normalize_bone_lengths      : every limb bone keeps one (median, L/R-averaged) length
  [NEW] E. stable_ground_alignment     : ground offset from toes+heels, smoothed over time (no per-frame snapping, no clamp)

Usage
  python scripts/p1_2_post_processing.py             # process all files, save outputs + metrics
  python scripts/p1_2_post_processing.py --vis NAME   # Viser: provided (left) vs enhanced (right)
"""

import argparse
import json
import os
import sys
from glob import glob

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")
os.makedirs(OUT_DIR, exist_ok=True)

FPS = 30

# BlazePose indices
L_LEG = [23, 25, 27, 29, 31]   # hip, knee, ankle, heel, foot index (left)
R_LEG = [24, 26, 28, 30, 32]   # same for right
FOOT_JOINTS = [29, 30, 31, 32]  # heels + toes
ARM_JOINTS = list(range(13, 23))  # elbows, wrists, fingers: move fast in a pitch -> filtered more gently
# Limb bones (parent -> child), listed so that a parent is always fixed before its child
LIMB_BONES = [
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),   # left arm + hand
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),   # right arm + hand
    (23, 25), (25, 27), (27, 29), (27, 31),             # left leg + foot
    (24, 26), (26, 28), (28, 30), (28, 32),             # right leg + foot
]
MIRROR = {11: 12, 13: 14, 15: 16, 17: 18, 19: 20, 21: 22,
          23: 24, 25: 26, 27: 28, 29: 30, 31: 32}
MIRROR.update({v: k for k, v in MIRROR.items()})


# ---------------------------------------------------------------------------
# [PROVIDED] loading + height correction (kept unchanged as the baseline)
# ---------------------------------------------------------------------------
def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3). NOTE: frames without a detection are silently dropped."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    pts_seq = []
    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts_seq.append(group[["x", "y", "z"]].values)
    return np.array(pts_seq, dtype=float)   # (T,33,3)


def create_height_corrected_target(raw_seq):
    """[PROVIDED] per-frame: lowest toe -> y=0, then clamp everything below 0."""
    seq = raw_seq.copy()
    LEFT_FOOT, RIGHT_FOOT = 31, 32
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    seq[:, :, 1] -= foot_y[:, None]
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)
    return seq


# ---------------------------------------------------------------------------
# [NEW] A. keep the real timeline and fill missing frames
# ---------------------------------------------------------------------------
def load_raw_keypoints_full(npz_path):
    """Return (T,33,3) on the full frame grid 0..max_frame, NaN where MediaPipe found nobody,
    plus the list of missing frame indices."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"]).astype(float)
    T = int(df["frame"].max()) + 1
    seq = np.full((T, 33, 3), np.nan)
    f = df["frame"].to_numpy(int)
    j = df["landmark"].to_numpy(int)
    seq[f, j] = df[["x", "y", "z"]].to_numpy()
    missing = [int(t) for t in np.where(np.isnan(seq[:, 0, 0]))[0]]
    return seq, missing


def interpolate_nans(seq):
    """Linear interpolation over time for every joint/axis (edges: nearest value)."""
    out = seq.copy()
    t = np.arange(len(seq))
    for j in range(seq.shape[1]):
        for k in range(3):
            v = out[:, j, k]
            bad = np.isnan(v)
            if bad.any() and (~bad).any():
                v[bad] = np.interp(t[bad], t[~bad], v[~bad])
    return out


# ---------------------------------------------------------------------------
# [NEW] B. left/right leg swap correction
# ---------------------------------------------------------------------------
def fix_left_right_swaps(seq, ratio=0.6):
    """MediaPipe sometimes gives the left leg the right label (and vice versa) for a few frames,
    especially when one leg is lifted and the body is seen from the side.
    Track the legs frame by frame: if exchanging the two legs makes the current frame much closer
    to the previous (already corrected) frame, the labels were swapped -> exchange them back.
    Returns corrected sequence and the list of frames that were swapped."""
    out = seq.copy()
    swapped = []
    for t in range(1, len(out)):
        prev, cur = out[t - 1], out[t]
        keep = np.linalg.norm(cur[L_LEG] - prev[L_LEG], axis=1).sum() + \
               np.linalg.norm(cur[R_LEG] - prev[R_LEG], axis=1).sum()
        swap = np.linalg.norm(cur[R_LEG] - prev[L_LEG], axis=1).sum() + \
               np.linalg.norm(cur[L_LEG] - prev[R_LEG], axis=1).sum()
        if swap < ratio * keep:
            cur[L_LEG], cur[R_LEG] = cur[R_LEG].copy(), cur[L_LEG].copy()
            swapped.append(t)
    return out, swapped


# ---------------------------------------------------------------------------
# [NEW] C. spike removal + temporal smoothing
# ---------------------------------------------------------------------------
def remove_outliers(seq, win=7, k=6.0, min_dev=0.08, min_dev_arm=0.30):
    """Hampel-style filter: a joint is a spike if it is far from its own running median.
    Spikes are set to NaN and re-filled by interpolation.
    Arms legitimately move very fast during the throw, so they need a larger deviation
    (30 cm) before being treated as a spike."""
    med = median_filter(seq, size=(win, 1, 1), mode="nearest")
    dev = np.linalg.norm(seq - med, axis=2)                       # (T,33)
    mad = np.median(dev, axis=0, keepdims=True) * 1.4826           # per-joint robust scale
    floor = np.full((1, seq.shape[1]), min_dev)
    floor[0, ARM_JOINTS] = min_dev_arm
    thr = np.maximum(k * mad, floor)
    mask = dev > thr
    out = seq.copy()
    out[mask] = np.nan
    return interpolate_nans(out), mask


def smooth_savgol(seq, window=9, window_arm=5, poly=3):
    """Savitzky-Golay: fits a local cubic over 9 frames (0.3 s at 30 fps).
    Removes frame-to-frame jitter while keeping peaks better than a moving average.
    Arms use a shorter window (5 frames) so the fast throwing motion is not flattened."""
    out = savgol_filter(seq, window_length=window, polyorder=poly, axis=0, mode="interp")
    out[:, ARM_JOINTS] = savgol_filter(seq[:, ARM_JOINTS], window_length=window_arm,
                                       polyorder=poly, axis=0, mode="interp")
    return out


# ---------------------------------------------------------------------------
# [NEW] D. constant bone lengths
# ---------------------------------------------------------------------------
def normalize_bone_lengths(seq):
    """Each limb bone gets one length = median over the sequence, averaged with its mirror bone.
    Directions are kept; children are moved together with their parent (forward kinematics)."""
    med = {b: np.nanmedian(np.linalg.norm(seq[:, b[1]] - seq[:, b[0]], axis=1)) for b in LIMB_BONES}
    target = {b: 0.5 * (med[b] + med[(MIRROR[b[0]], MIRROR[b[1]])]) for b in LIMB_BONES}
    out = seq.copy()
    for (p, c) in LIMB_BONES:
        d = seq[:, c] - seq[:, p]                                   # original direction
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        out[:, c] = out[:, p] + d * target[(p, c)]
    return out, target


# ---------------------------------------------------------------------------
# [NEW] E. stable ground alignment (replaces per-frame snapping + clamp)
# ---------------------------------------------------------------------------
def stable_ground_alignment(seq, win=9):
    """Ground = lowest of heels AND toes (the provided code ignores heels, so heels went
    below 0 and were clamped). The offset is median+Savitzky-Golay filtered over time, so a
    wrong foot in one frame cannot make the whole body jump. A small final correction only
    lifts frames where a foot would still go through the floor."""
    g = np.min(seq[:, FOOT_JOINTS, 1], axis=1)
    g_s = savgol_filter(median_filter(g, size=win, mode="nearest"), win, 2, mode="interp")
    out = seq.copy()
    out[:, :, 1] -= g_s[:, None]
    pen = np.minimum(np.min(out[:, FOOT_JOINTS, 1], axis=1), 0)      # <0 only if penetrating
    out[:, :, 1] -= pen[:, None]
    return out


def enhance(raw_full):
    """Full enhanced pipeline A -> E. Returns sequence and a log for the report."""
    log = {}
    seq = interpolate_nans(raw_full)                                  # A
    seq, swapped = fix_left_right_swaps(seq)                          # B
    log["swapped_frames"] = swapped
    seq, mask = remove_outliers(seq)                                  # C-1
    log["spikes_removed"] = int(mask.sum())
    seq = smooth_savgol(seq)                                          # C-2
    seq, lengths = normalize_bone_lengths(seq)                        # D
    seq = stable_ground_alignment(seq)                                # E
    return seq, log


# ---------------------------------------------------------------------------
# Evaluation metrics (used for the before/after comparison)
# ---------------------------------------------------------------------------
def motion_metrics(seq, still=slice(0, 25)):
    vel = np.linalg.norm(np.diff(seq, axis=0), axis=2) * FPS              # (T-1,33) m/s
    acc = np.linalg.norm(np.diff(seq, 2, axis=0), axis=2) * FPS ** 2      # (T-2,33) m/s^2
    leg_vel = vel[:, L_LEG[1:] + R_LEG[1:]]
    bone_cv = [np.nanstd(L) / np.nanmean(L) for L in
               (np.linalg.norm(seq[:, c] - seq[:, p], axis=1) for p, c in LIMB_BONES[:2] + LIMB_BONES[5:7] + LIMB_BONES[10:12] + LIMB_BONES[14:16])]
    pelvis_y = seq[:, [23, 24], 1].mean(1)
    feet_y = seq[:, FOOT_JOINTS, 1]
    return {
        "leg_spike_frames(>10m/s)": int(np.sum(np.nanmax(leg_vel, 1) > 10)),
        "max_leg_speed_mps": float(np.nanmax(leg_vel)),
        "jitter_still_mps2": float(np.nanmean(acc[still])),
        "mean_acc_all_mps2": float(np.nanmean(acc)),
        "bone_length_cv_pct": float(100 * np.mean(bone_cv)),
        "max_pelvis_vertical_speed_mps": float(np.nanmax(np.abs(np.diff(pelvis_y))) * FPS),
        "min_foot_height_m": float(np.nanmin(feet_y)),
        "throwing_wrist_peak_speed_mps": float(np.nanmax(vel[:, 16])),
    }


def export_unity_csv(motion, output_path):
    """[PROVIDED] motion (T,33,3) -> Unity CSV (frame, landmark, x, y, z, visibility)."""
    T, n, _ = motion.shape
    rows = [[t, j, float(motion[t, j, 0]), float(motion[t, j, 1]), float(motion[t, j, 2]), 1.0]
            for t in range(T) for j in range(n)]
    df = pd.DataFrame(rows, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Unity CSV saved: {output_path}  (frames {T}, rows {len(df)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vis", help="base name to play in Viser (provided vs enhanced)")
    args = ap.parse_args()

    if args.vis:
        from utils.viser_test import PoseViser
        a = np.load(os.path.join(OUT_DIR, f"{args.vis}_target_full.npy"))
        b = np.load(os.path.join(OUT_DIR, f"{args.vis}_enhanced.npy"))
        PoseViser(fps=FPS).play_two_sequences(a, b, offset=1.5)
        return

    paths = sorted(glob(f"{RAW_KEYPOINTS_DIR}/*.npz"))
    print(f"Found {len(paths)} raw keypoint files")
    for path in paths:
        base = os.path.basename(path).replace(".npz", "")

        # Baseline exactly as provided
        raw_seq = load_raw_keypoints(path)
        np.save(os.path.join(OUT_DIR, f"{base}_raw.npy"), raw_seq)
        target = create_height_corrected_target(raw_seq)
        np.save(os.path.join(OUT_DIR, f"{base}_target.npy"), target)
        export_unity_csv(target, os.path.join(OUT_DIR, f"{base}_target.csv"))

        # Same baseline on the full timeline (NaN for missing frames) -> fair comparison
        raw_full, missing = load_raw_keypoints_full(path)
        target_full = create_height_corrected_target(raw_full)
        np.save(os.path.join(OUT_DIR, f"{base}_raw_full.npy"), raw_full)
        np.save(os.path.join(OUT_DIR, f"{base}_target_full.npy"), interpolate_nans(target_full))

        # Enhanced pipeline
        enhanced, log = enhance(raw_full)
        log["missing_frames"] = missing
        np.save(os.path.join(OUT_DIR, f"{base}_enhanced.npy"), enhanced)
        export_unity_csv(enhanced, os.path.join(OUT_DIR, f"{base}_enhanced.csv"))

        # how many joints the provided clamp had to flatten (they were below the floor)
        pre = raw_full.copy()
        pre[:, :, 1] -= np.minimum(pre[:, 31, 1], pre[:, 32, 1])[:, None]
        log["provided_clamped_joints"] = int(np.nansum(pre[:, :, 1] < 0))
        log["provided_clamped_heels"] = int(np.nansum(pre[:, [29, 30], 1] < 0))
        report = {"log": log,
                  "raw": motion_metrics(raw_full),
                  "provided": motion_metrics(target_full),
                  "enhanced": motion_metrics(enhanced)}
        with open(os.path.join(OUT_DIR, f"{base}_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\n[{base}] missing frames: {missing} | swapped frames: {len(log['swapped_frames'])} "
              f"| spikes removed: {log['spikes_removed']} | provided clamp flattened "
              f"{log['provided_clamped_joints']} joints ({log['provided_clamped_heels']} heels)")
        for k in report["raw"]:
            print(f"  {k:<32} raw {report['raw'][k]:>9.3f} | provided {report['provided'][k]:>9.3f} "
                  f"| enhanced {report['enhanced'][k]:>9.3f}")

    print("\nDone. Visualize: python scripts/p1_2_post_processing.py --vis <name>")


if __name__ == "__main__":
    main()
