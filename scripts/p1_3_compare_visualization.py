"""
p1_3_compare_visualization.py — before/after figures and video for the report.

  python scripts/p1_3_compare_visualization.py baseball_pitch_01

Needs the outputs of p1_2_post_processing.py (data/processed/<name>_*.npy).
Writes to data/figures/:
  fig1_raw_problems.png      raw data problems (foot height, speed spikes, bone length)
  fig2_lr_swap_frames.jpg    video frames with MediaPipe's left/right leg labels (needs mediapipe)
  fig3_snapshots.png         side-view skeletons: provided vs enhanced
  fig4_timeseries.png        provided vs enhanced over time
  compare.mp4                video | provided | enhanced, side by side
"""
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
FIG = os.path.join(ROOT, "data", "figures")
VID = os.path.join(ROOT, "data", "raw_videos")
os.makedirs(FIG, exist_ok=True)
FPS = 30

_names = {x.name for x in matplotlib.font_manager.fontManager.ttflist}
for f in ["Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic"]:   # Korean labels on Windows / macOS / Linux
    if f in _names:
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False

C_LEFT, C_RIGHT, C_BODY = "#2563EB", "#EA580C", "#6B7280"
C_PROV, C_ENH = "#9CA3AF", "#0F766E"
BODY = [(11, 12), (11, 23), (12, 24), (23, 24), (11, 13), (13, 15), (12, 14), (14, 16), (0, 11), (0, 12)]
LEFT_LEG = [(23, 25), (25, 27), (27, 29), (29, 31), (27, 31)]
RIGHT_LEG = [(24, 26), (26, 28), (28, 30), (30, 32), (28, 32)]


def draw_skel(ax, p, lw=2.2):
    for a, b in BODY:
        ax.plot([p[a, 0], p[b, 0]], [p[a, 1], p[b, 1]], color=C_BODY, lw=lw)
    for a, b in LEFT_LEG:
        ax.plot([p[a, 0], p[b, 0]], [p[a, 1], p[b, 1]], color=C_LEFT, lw=lw + 0.6)
    for a, b in RIGHT_LEG:
        ax.plot([p[a, 0], p[b, 0]], [p[a, 1], p[b, 1]], color=C_RIGHT, lw=lw + 0.6)


def bone(seq, a, b):
    return np.linalg.norm(seq[:, a] - seq[:, b], axis=1)


def main(name):
    raw = np.load(os.path.join(PROC, f"{name}_raw_full.npy"))
    prov = np.load(os.path.join(PROC, f"{name}_target_full.npy"))
    enh = np.load(os.path.join(PROC, f"{name}_enhanced.npy"))
    T = len(raw)
    t = np.arange(T) / FPS
    missing = np.where(np.isnan(raw[:, 0, 0]))[0]

    # ---- fig1: raw problems -------------------------------------------------
    plt.rcParams["font.size"] = 9
    fig, ax = plt.subplots(2, 1, figsize=(6.6, 3.9), sharex=True)
    ax[0].plot(t, raw[:, 31, 1], color=C_LEFT, label="왼발 끝 (31)")
    ax[0].plot(t, raw[:, 32, 1], color=C_RIGHT, label="오른발 끝 (32)")
    ax[0].axhline(0, color="k", lw=0.8, ls="--")
    ax[0].axvspan(7.3, 7.95, color="#FDE68A", alpha=0.5, lw=0)
    ax[0].set_ylabel("높이 y (m)")
    ax[0].set_title("① 발이 바닥(y=0)보다 약 0.8 m 아래   ② 노란 구간: 좌우 발 라벨 뒤바뀜", fontsize=9)
    ax[0].legend(loc="upper left", fontsize=8, ncol=2)
    sp = np.nanmax(np.linalg.norm(np.diff(raw[:, 25:33], axis=0), axis=2), 1) * FPS
    ax[1].plot(t[1:], sp, color="#DC2626")
    ax[1].axhline(10, color="k", lw=0.8, ls=":")
    for m in missing:
        ax[1].axvline(m / FPS, color="gray", ls=":")
        ax[1].text(m / FPS - 0.05, 30, f"⑤ 누락 #{m} ", fontsize=8, ha="right")
    ax[1].set_ylabel("다리 관절\n최대 속도 (m/s)")
    ax[1].set_xlabel("시간 (s)")
    ax[1].set_title("③ 튀는 값: 한 프레임 만에 최대 42 m/s 이동", fontsize=9)
    for a in ax:
        a.grid(alpha=0.25)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(FIG, "fig1_raw_problems.png"), dpi=220)
    plt.close(fig)

    # ---- fig3: snapshots ----------------------------------------------------
    ks = [30, 165, 218, 222, 226, 232]
    fig, axs = plt.subplots(2, len(ks), figsize=(8.4, 3.6), sharex=True, sharey=True)
    for r, (S, lab) in enumerate([(prov, "제공 코드"), (enh, "개선 (A~E)")]):
        for a, k in zip(axs[r], ks):
            draw_skel(a, S[k])
            a.axhline(0, color="k", lw=1)
            a.set_xlim(-1.0, 1.0)
            a.set_ylim(-0.1, 2.0)
            a.set_aspect("equal")
            a.set_xticks([])
            a.set_yticks([])
            a.set_title(f"{lab} #{k}", fontsize=8)
    fig.text(0.5, 0.01, "파랑 = 왼다리 라벨, 주황 = 오른다리 라벨  (#218~#232: 투구 후 오른다리를 차올리는 구간)",
             ha="center", fontsize=8)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.08, wspace=0.05, hspace=0.25)
    fig.savefig(os.path.join(FIG, "fig3_snapshots.png"), dpi=220)
    plt.close(fig)

    # ---- fig4: time series provided vs enhanced -----------------------------
    fig, ax = plt.subplots(3, 1, figsize=(6.4, 5.3), sharex=True)
    ax[0].plot(t, prov[:, 32, 1], color=C_PROV, label="제공 코드")
    ax[0].plot(t, enh[:, 32, 1], color=C_ENH, label="개선")
    ax[0].set_ylabel("오른발 끝 높이 (m)")
    ax[0].set_title("오른발 끝 높이: 뒤바뀜 구간의 0 ↔ 1.3 m 순간이동 제거", fontsize=9)
    ax[0].legend(loc="upper left", fontsize=8)
    pv = lambda S: S[:, [23, 24], 1].mean(1)
    ax[1].plot(t, pv(prov), color=C_PROV, label="제공 코드")
    ax[1].plot(t, pv(enh), color=C_ENH, label="개선")
    ax[1].set_ylabel("골반 높이 (m)")
    ax[1].set_title("골반 높이: 기준 발이 바뀔 때의 덜컥거림 제거 (수직 속도 최대 5.7 → 0.9 m/s)", fontsize=9)
    sp = lambda S: np.nanmax(np.linalg.norm(np.diff(S[:, 25:33], axis=0), axis=2), 1) * FPS
    ax[2].plot(t[1:], sp(prov), color=C_PROV, label="제공 코드")
    ax[2].plot(t[1:], sp(enh), color=C_ENH, label="개선")
    ax[2].axhline(10, color="k", lw=0.8, ls=":")
    ax[2].set_ylabel("다리 관절\n최대 속도 (m/s)")
    ax[2].set_xlabel("시간 (s)")
    ax[2].set_title("다리 관절 속도: 10 m/s 넘는 튐 11프레임 → 0프레임", fontsize=9)
    for a in ax:
        a.grid(alpha=0.25)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(FIG, "fig4_timeseries.png"), dpi=220)
    plt.close(fig)

    # ---- fig2 + video need the source video ---------------------------------
    vpath = os.path.join(VID, f"{name}.mp4")
    if not os.path.exists(vpath):
        print("video not found, skipping fig2 and compare.mp4")
        return
    frames = []
    cap = cv2.VideoCapture(vpath)
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()

    try:   # fig2: MediaPipe's own L/R labels drawn on the video (2D landmarks)
        import mediapipe as mp
        pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                                      min_detection_confidence=0.5, min_tracking_confidence=0.5)
        show = [216, 219, 220, 221, 223, 226]
        tiles = []
        for i, fr in enumerate(frames[:max(show) + 1]):
            res = pose.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            if i not in show:
                continue
            g = fr.copy()
            h, w = g.shape[:2]
            if res.pose_landmarks:
                L = np.array([[l.x * w, l.y * h] for l in res.pose_landmarks.landmark]).astype(int)
                for seg, col in [(LEFT_LEG, (235, 99, 37)), (RIGHT_LEG, (12, 88, 234))]:   # BGR
                    for a, b in seg:
                        cv2.line(g, tuple(L[a]), tuple(L[b]), col, 10)
            cx = int(np.nanmean(L[[23, 24], 0])) if res.pose_landmarks else w // 2
            x0 = int(np.clip(cx - 450, 0, w - 900))
            tile = cv2.resize(g[150:h - 50, x0:x0 + 900], (360, int(360 * (h - 200) / 900)))
            cv2.putText(tile, f"#{i}", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            tiles.append(tile)
        cv2.imwrite(os.path.join(FIG, "fig2_lr_swap_frames.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 90])
    except ImportError:
        print("mediapipe not installed, skipping fig2")

    # compare.mp4: video | provided | enhanced
    plt.rcParams["font.size"] = 10
    H = 540
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 4.0), dpi=100)
    writer = None
    for k in range(T):
        for a, S, lab in [(axs[0], prov, "제공 코드 (높이 보정만)"), (axs[1], enh, "개선 (A~E)")]:
            a.cla()
            draw_skel(a, S[k], lw=2.5)
            a.axhline(0, color="k", lw=1)
            a.set_xlim(-1.0, 1.0)
            a.set_ylim(-0.1, 2.0)
            a.set_aspect("equal")
            a.set_xticks([])
            a.set_yticks([])
            a.set_title(lab, fontsize=11)
        fig.suptitle(f"frame {k}  ({k / FPS:.2f} s)   파랑=왼다리, 주황=오른다리", fontsize=10)
        fig.canvas.draw()
        plot = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)
        plot = cv2.resize(plot, (int(plot.shape[1] * H / plot.shape[0]), H))
        fr = frames[min(k, len(frames) - 1)]
        fr = cv2.resize(fr, (int(fr.shape[1] * H / fr.shape[0]), H))
        canvas = np.hstack([fr, plot])
        canvas = canvas[:, : canvas.shape[1] // 2 * 2]
        if writer is None:
            writer = cv2.VideoWriter(os.path.join(FIG, "compare_raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     FPS, (canvas.shape[1], canvas.shape[0]))
        writer.write(canvas)
    writer.release()
    plt.close(fig)
    print("figures + video saved to", FIG)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "baseball_pitch_01")
