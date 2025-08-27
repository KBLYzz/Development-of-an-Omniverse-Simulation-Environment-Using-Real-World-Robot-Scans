import matplotlib
matplotlib.use("TkAgg")

import cv2
import matplotlib.pyplot as plt
import numpy as np
import csv
import os

REAL_PATH = "real.png"
SIM_PATH  = "sim.png"
RES_M_PER_PX = 0.05
TEXT_BAND = 120

OUT_CSV = "measurements.csv"
OUT_PNG = "measurements_annot.png"
TITLE = ("Click 2 pts on REAL (left), then 2 on SIM (right).  "
         "Keys: n=finalize, z=undo, s=save, q=quit")
LABEL_PREFIX = "meas_"

real = cv2.imread(REAL_PATH, cv2.IMREAD_GRAYSCALE)
sim  = cv2.imread(SIM_PATH,  cv2.IMREAD_GRAYSCALE)
if real is None or sim is None:
    raise FileNotFoundError("Check REAL_PATH / SIM_PATH.")

H = real.shape[0]
sim_vis = cv2.resize(sim, (int(sim.shape[1] * H / sim.shape[0]), H),
                     interpolation=cv2.INTER_NEAREST)

fig, axes = plt.subplots(1, 2, figsize=(12, 6))
fig.suptitle(TITLE, fontsize=10)
axes[0].imshow(real, cmap="gray"); axes[0].set_title("REAL scan"); axes[0].axis("off")
axes[1].imshow(sim_vis, cmap="gray"); axes[1].set_title("SIM scan"); axes[1].axis("off")
plt.tight_layout(rect=[0, 0, 1, 0.95])

clicks = []
records = []
counter = 1

annot = np.hstack([real, sim_vis])
annot_bgr = cv2.cvtColor(annot, cv2.COLOR_GRAY2BGR)

def euclid(p1, p2):
    return float(np.hypot(p1[0]-p2[0], p1[1]-p2[1]))

def redraw():
    axes[0].imshow(real, cmap="gray"); axes[0].axis("off")
    axes[1].imshow(sim_vis, cmap="gray"); axes[1].axis("off")
    axes[0].set_title("REAL scan"); axes[1].set_title("SIM scan")
    for rec in records:
        (x1,y1),(x2,y2) = rec["p1_real"], rec["p2_real"]
        axes[0].plot([x1,x2], [y1,y2], color="lime", linewidth=2)
        (x3,y3),(x4,y4) = rec["p1_sim_vis"], rec["p2_sim_vis"]
        axes[1].plot([x3,x4], [y3,y4], color="red", linewidth=2)
    for i,(x,y) in enumerate(clicks):
        ax = axes[0] if i < 2 else axes[1]
        ax.plot(x, y, "o", color=("lime" if i<2 else "red"), markersize=5)
    fig.canvas.draw_idle()

def draw_summary_image():
    base = annot_bgr.copy()
    band = np.full((TEXT_BAND, base.shape[1], 3), 255, np.uint8)
    img = np.vstack([base, band])
    y0 = base.shape[0] + 30
    step = 24
    for i, rec in enumerate(records):
        s = (f'{rec["label"]}: real {rec["real_m"]:.3f} m, '
             f'sim {rec["sim_m"]:.3f} m, err {rec["rel_err"]:.2f}%')
        cv2.putText(img, s, (10, y0 + i*step),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,0,0), 1, cv2.LINE_AA)
    errs = [r["rel_err"] for r in records if np.isfinite(r["rel_err"])]
    if errs:
        mean = float(np.mean(errs)); std = float(np.std(errs)); mx = float(np.max(errs))
        summary = f'Summary: mean={mean:.2f}%, std={std:.2f}%, max={mx:.2f}%'
        cv2.putText(img, summary, (10, y0 + len(records)*step + 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,0,0), 1, cv2.LINE_AA)
    cv2.imwrite(OUT_PNG, img)
    print(f"Saved annotation: {OUT_PNG}")

def on_click(event):
    if event.inaxes not in [axes[0], axes[1]]:
        return
    if event.xdata is None or event.ydata is None:
        return
    if len(clicks) < 2 and event.inaxes is not axes[0]:
        return
    if 2 <= len(clicks) < 4 and event.inaxes is not axes[1]:
        return
    clicks.append((event.xdata, event.ydata))
    redraw()

def on_key(event):
    global clicks, counter
    k = (event.key or "").lower()
    if k == "z":
        if clicks:
            clicks.pop()
            redraw()
    elif k == "s":
        draw_summary_image()
    elif k == "n":
        if len(clicks) < 4:
            print("Need 4 clicks: two on REAL (left), then two on SIM (right).")
            return
        p1r, p2r, p1s, p2s = clicks[:4]
        clicks = []
        d_real_px = euclid(p1r, p2r)
        d_sim_px  = euclid(p1s, p2s)
        d_real_m  = d_real_px * RES_M_PER_PX
        d_sim_m   = d_sim_px  * RES_M_PER_PX
        rel_err   = abs(d_sim_m - d_real_m) / d_real_m * 100 if d_real_m>1e-9 else float("nan")
        label = f"{LABEL_PREFIX}{counter:03d}"
        counter += 1
        rec = dict(label=label, p1_real=p1r, p2_real=p2r,
                   p1_sim_vis=p1s, p2_sim_vis=p2s,
                   real_m=d_real_m, sim_m=d_sim_m, rel_err=rel_err)
        records.append(rec)
        print(f"[Saved] {label}: real={d_real_m:.3f} m, sim={d_sim_m:.3f} m, err={rel_err:.2f}%")
        write_header = not os.path.exists(OUT_CSV)
        with open(OUT_CSV, "a", newline="") as f:
            w = csv.writer(f)
            if write_header:
                w.writerow(["Item", "real_m", "sim_m", "Rel. error (%)"])
            w.writerow([label, f"{d_real_m:.3f}", f"{d_sim_m:.3f}", f"{rel_err:.2f}"])
        redraw()
    elif k == "q":
        errs = [r["rel_err"] for r in records if np.isfinite(r["rel_err"])]
        if errs:
            mean = float(np.mean(errs)); std = float(np.std(errs)); mx = float(np.max(errs))
            print(f"[Summary] N={len(errs)}  mean±std={mean:.2f}±{std:.2f}%  max={mx:.2f}%")
        draw_summary_image()
        plt.close(fig)

fig.canvas.mpl_connect("button_press_event", on_click)
fig.canvas.mpl_connect("key_press_event", on_key)
redraw()
plt.show()
