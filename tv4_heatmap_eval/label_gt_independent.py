import argparse
import csv
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np

COURT_W = 6.10
COURT_L = 6.70
SINGLES_MIN = 0.46
SINGLES_MAX = 5.64
SHORT_SRV = 1.98
LONG_DBL = 5.94

# 8 giao diem vach trang BWF de nhin nhat (Y=0 tai luoi, Y=6.70 tai cuoi san gan)
COURT_PTS = [
    ("1/8: Short-Srv x Left Doubles (0.00, 1.98)", (0.00, SHORT_SRV)),
    ("2/8: Short-Srv x Center Line  (3.05, 1.98)", (3.05, SHORT_SRV)),
    ("3/8: Short-Srv x Right Doubles(6.10, 1.98)", (6.10, SHORT_SRV)),
    ("4/8: Long-Dbl  x Left Doubles (0.00, 5.94)", (0.00, LONG_DBL)),
    ("5/8: Long-Dbl  x Right Doubles(6.10, 5.94)", (6.10, LONG_DBL)),
    ("6/8: Baseline  x Left Doubles (0.00, 6.70)", (0.00, COURT_L)),
    ("7/8: Baseline  x Center Line  (3.05, 6.70)", (3.05, COURT_L)),
    ("8/8: Baseline  x Right Doubles(6.10, 6.70)", (6.10, COURT_L)),
]


def draw_loupe(vis, orig, mx, my, scale, top_bar=46):
    h, w = orig.shape[:2]
    dw, dh = vis.shape[1], vis.shape[0]
    ox = int(np.clip(round(mx / scale), 0, w - 1))
    oy = int(np.clip(round(my / scale), 0, h - 1))
    rad = 34
    pad = cv2.copyMakeBorder(orig, rad, rad, rad, rad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    crop = pad[oy:oy + 2 * rad, ox:ox + 2 * rad]
    loupe = cv2.resize(crop, (176, 176), interpolation=cv2.INTER_NEAREST)
    cv2.line(loupe, (88, 0), (88, 176), (0, 255, 255), 1)
    cv2.line(loupe, (0, 88), (176, 88), (0, 255, 255), 1)
    cv2.rectangle(loupe, (0, 0), (175, 175), (240, 240, 240), 2)
    # Tu ne goc con tro chuot
    lx = 10 if mx > dw - 220 else dw - 186
    ly = top_bar + 8
    vis[ly:ly + 176, lx:lx + 176] = loupe


def collect_court_gt(bg_img, w, h):
    scale = min(1280.0 / w, 720.0 / h, 1.0)
    dw, dh = int(round(w * scale)), int(round(h * scale))
    win = "PHASE 1: Click 8 BWF white intersections (Independent H_gt)"
    state = {"mx": dw // 2, "my": dh // 2, "pts": []}

    def on_mouse(event, x, y, flags, param):
        state["mx"], state["my"] = x, y
        if event == cv2.EVENT_LBUTTONDOWN and len(state["pts"]) < len(COURT_PTS):
            state["pts"].append((x / scale, y / scale))

    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        vis = cv2.resize(bg_img, (dw, dh), interpolation=cv2.INTER_AREA)
        cv2.rectangle(vis, (0, 0), (dw, 44), (24, 34, 28), -1)
        n = len(state["pts"])
        if n < len(COURT_PTS):
            msg = f"Click {COURT_PTS[n][0]}  |  u: Undo  |  r: Reset  |  q: Quit"
        else:
            msg = "Done 8/8! Check green grid vs white lines -> Enter: Accept  |  r: Redo  |  u: Undo"
        cv2.putText(vis, msg, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 250, 240), 1, cv2.LINE_AA)

        for idx, (pu, pv) in enumerate(state["pts"]):
            px, py = int(round(pu * scale)), int(round(pv * scale))
            cv2.circle(vis, (px, py), 5, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(vis, (px, py), 3, (60, 255, 80), -1, cv2.LINE_AA)
            cv2.putText(vis, str(idx + 1), (px + 6, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 255, 80), 1, cv2.LINE_AA)

        H_gt_c2i = None
        if n == len(COURT_PTS):
            obj = np.array([p[1] for p in COURT_PTS], dtype=np.float64)
            img = np.array(state["pts"], dtype=np.float64)
            H_gt_c2i, _ = cv2.findHomography(obj, img, method=0)
            if H_gt_c2i is not None:
                segs = [
                    ((0, 0), (COURT_W, 0)), ((0, SHORT_SRV), (COURT_W, SHORT_SRV)),
                    ((0, LONG_DBL), (COURT_W, LONG_DBL)), ((0, COURT_L), (COURT_W, COURT_L)),
                    ((0, 0), (0, COURT_L)), ((COURT_W, 0), (COURT_W, COURT_L)),
                    ((SINGLES_MIN, 0), (SINGLES_MIN, COURT_L)), ((SINGLES_MAX, 0), (SINGLES_MAX, COURT_L)),
                    ((3.05, SHORT_SRV), (3.05, COURT_L)),
                ]
                for p1, p2 in segs:
                    pr = cv2.perspectiveTransform(np.array([[p1, p2]], dtype=np.float64), H_gt_c2i)[0]
                    a = (int(round(pr[0, 0] * scale)), int(round(pr[0, 1] * scale)))
                    b = (int(round(pr[1, 0] * scale)), int(round(pr[1, 1] * scale)))
                    cv2.line(vis, a, b, (60, 255, 80), 1, cv2.LINE_AA)
        else:
            draw_loupe(vis, bg_img, state["mx"], state["my"], scale, top_bar=44)

        cv2.imshow(win, vis)
        k = cv2.waitKey(25) & 0xFF
        if k in (13, 32) and n == len(COURT_PTS) and H_gt_c2i is not None:
            cv2.destroyAllWindows()
            return H_gt_c2i, state["pts"]
        elif k == ord("u") and n > 0:
            state["pts"].pop()
        elif k == ord("r"):
            state["pts"].clear()
        elif k in (ord("q"), 27):
            cv2.destroyAllWindows()
            raise SystemExit("Da thoat o Phase 1.")


def resolve_tv1_homography(h_json_path, gt_img_pts):
    h_obj = json.loads(h_json_path.read_text(encoding="utf-8-sig"))
    cands = []

    def walk(x, prefix=""):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, f"{prefix}.{k}".lower())
        elif isinstance(x, list) and len(x) == 3 and all(isinstance(r, list) and len(r) == 3 for r in x):
            try:
                arr = np.array(x, dtype=np.float64)
                if np.all(np.isfinite(arr)) and abs(np.linalg.det(arr)) > 1e-12:
                    cands.append((prefix, arr))
            except Exception:
                pass

    walk(h_obj)
    gt_px = np.array(gt_img_pts, dtype=np.float64)
    best = None
    for key, arr in cands:
        for mode, mat_c2i in (("direct", arr), ("inv", np.linalg.inv(arr))):
            for y_off in (0.0, COURT_L):
                obj = np.array([[[p[1][0], p[1][1] + y_off] for p in COURT_PTS]], dtype=np.float64)
                proj = cv2.perspectiveTransform(obj, mat_c2i)[0]
                if not np.all(np.isfinite(proj)):
                    continue
                err = float(np.mean(np.linalg.norm(proj - gt_px, axis=1)))
                if best is None or err < best[0]:
                    best = (err, key, mode, y_off, mat_c2i)
    if best is None or best[0] > 80.0:
        raise ValueError(f"Khong khop duoc ma tran TV1 voi 8 giao diem (best err={None if best is None else best[0]})")
    _, key, mode, y_off, H_tv1_c2i = best
    print(f"[TV1 H] key={key} ({mode}), y_origin_offset={y_off}m, match_px={best[0]:.2f}px")
    return H_tv1_c2i, np.linalg.inv(H_tv1_c2i), y_off


def eval_tv1_vs_gt(H_tv1_c2i, H_tv1_i2c, y_off, H_gt_c2i, H_gt_i2c, gt_img_pts):
    gt_px = np.array(gt_img_pts, dtype=np.float64)
    # 1. Self-consistency fit residual of H_gt itself (shows human clicking precision)
    obj0 = np.array([[[p[1][0], p[1][1]] for p in COURT_PTS]], dtype=np.float64)
    gt_fit_px = np.linalg.norm(cv2.perspectiveTransform(obj0, H_gt_c2i)[0] - gt_px, axis=1)

    # 2. TV1 vs H_gt at the 8 clicked intersections
    obj_off = np.array([[[p[1][0], p[1][1] + y_off] for p in COURT_PTS]], dtype=np.float64)
    tv1_proj_px = cv2.perspectiveTransform(obj_off, H_tv1_c2i)[0]
    corner_px_err = np.linalg.norm(tv1_proj_px - gt_px, axis=1)

    tv1_unproj_m = cv2.perspectiveTransform(gt_px.reshape(1, -1, 2), H_tv1_i2c)[0]
    tv1_unproj_m[:, 1] -= y_off
    corner_cm_err = 100.0 * np.linalg.norm(tv1_unproj_m - obj0[0], axis=1)

    # 3. Spatial error across full near-court singles grid (0.46..5.64 x 0..6.70)
    xs = np.linspace(SINGLES_MIN, SINGLES_MAX, 11)
    ys = np.linspace(0.0, COURT_L, 14)
    grid_pts = np.array([[[x, y + y_off] for y in ys for x in xs]], dtype=np.float64)
    tv1_grid_px = cv2.perspectiveTransform(grid_pts, H_tv1_c2i)
    mapped_to_gt_m = cv2.perspectiveTransform(tv1_grid_px, H_gt_i2c)[0]
    true_m = np.array([[x, y] for y in ys for x in xs], dtype=np.float64)
    grid_cm_err = 100.0 * np.linalg.norm(mapped_to_gt_m - true_m, axis=1)

    return {
        "gt_click_fit_mean_px": round(float(gt_fit_px.mean()), 2),
        "gt_click_fit_max_px": round(float(gt_fit_px.max()), 2),
        "tv1_vs_gt_8pts_mean_px": round(float(corner_px_err.mean()), 2),
        "tv1_vs_gt_8pts_max_px": round(float(corner_px_err.max()), 2),
        "tv1_vs_gt_8pts_mean_cm": round(float(corner_cm_err.mean()), 2),
        "tv1_vs_gt_8pts_max_cm": round(float(corner_cm_err.max()), 2),
        "tv1_vs_gt_singles_grid_mean_cm": round(float(grid_cm_err.mean()), 2),
        "tv1_vs_gt_singles_grid_p95_cm": round(float(np.percentile(grid_cm_err, 95)), 2),
        "tv1_vs_gt_singles_grid_max_cm": round(float(grid_cm_err.max()), 2),
    }


def grid_cell(xm, ym):
    if not (SINGLES_MIN <= xm <= SINGLES_MAX and 0.0 <= ym <= COURT_L):
        return None
    c = min(2, int((xm - SINGLES_MIN) / ((SINGLES_MAX - SINGLES_MIN) / 3.0)))
    r = min(2, int(ym / (COURT_L / 3.0)))
    return (r, c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--match-id", required=True)
    ap.add_argument("--n-valid", type=int, default=40)
    ap.add_argument("--n-rej", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tv3_dir = Path("pipeline_TV1_to_TV3/outputs") / args.match_id
    tv3_csv = tv3_dir / "trajectory_tv3_clean.csv"
    h_json = tv3_dir / "tv1_calibration" / f"{args.match_id}_homography.json"
    bg_png = tv3_dir / "tv1_calibration" / f"{args.match_id}_bg.png"

    cap = cv2.VideoCapture(str(args.video))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_vid_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if bg_png.exists():
        bg_img = cv2.imread(str(bg_png))
    else:
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(300, total_vid_frames // 2))
        ok, bg_img = cap.read()
        if not ok:
            raise SystemExit("Khong doc duoc anh nen.")
    if bg_img.shape[1] != w or bg_img.shape[0] != h:
        bg_img = cv2.resize(bg_img, (w, h))

    # --- PHASE 1: INDEPENDENT H_gt ---
    H_gt_c2i, gt_img_pts = collect_court_gt(bg_img, w, h)
    H_gt_i2c = np.linalg.inv(H_gt_c2i)
    H_tv1_c2i, H_tv1_i2c, y_off = resolve_tv1_homography(h_json, gt_img_pts)
    tv1_metrics = eval_tv1_vs_gt(H_tv1_c2i, H_tv1_i2c, y_off, H_gt_c2i, H_gt_i2c, gt_img_pts)
    print("\n=== KET QUA PHASE 1 (TV1 vs H_gt doc lap) ===")
    print(json.dumps(tv1_metrics, indent=2, ensure_ascii=False))

    # --- LOAD & STRATIFIED-SAMPLE TV3 ROWS ---
    all_rows = []
    with open(tv3_csv, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                fid = int(float(r["frame_id"]))
                t_s = float(r["time_s"])
            except Exception:
                continue
            is_v = str(r.get("is_valid", "0")).strip() == "1"
            xm = ym = float("nan")
            if r.get("X_m", "") != "":
                try:
                    xm = float(r["X_m"])
                except Exception:
                    pass
            if r.get("Y_m", "") != "":
                try:
                    ym = float(r["Y_m"])
                except Exception:
                    pass
            elif r.get("court_y_m", "") != "":
                try:
                    ym = float(r["court_y_m"]) - COURT_L
                except Exception:
                    pass
            all_rows.append({
                "frame_id": fid,
                "time_s": t_s,
                "is_valid": is_v and math.isfinite(xm) and math.isfinite(ym),
                "X_m": xm,
                "Y_m": ym,
                "reason": (r.get("reason") or "").strip(),
            })

    val_rows = [r for r in all_rows if r["is_valid"]]
    rej_rows = [r for r in all_rows if not r["is_valid"] and r["reason"] != "after_target_duration"]
    if not rej_rows:
        rej_rows = [r for r in all_rows if not r["is_valid"]]

    pick_v = [val_rows[int(i)] for i in np.linspace(0, len(val_rows) - 1, min(args.n_valid, len(val_rows)), dtype=int)]
    pick_r = [rej_rows[int(i)] for i in np.linspace(0, len(rej_rows) - 1, min(args.n_rej, len(rej_rows)), dtype=int)] if rej_rows else []
    samples = pick_v + pick_r
    rng = random.Random(args.seed)
    rng.shuffle(samples)  # Xao tron de cham mu hoan toan (khong biet frame nao kept/rejected!)

    # --- PHASE 2: BLIND FOOT & PLAY/NON-PLAY LABELING ---
    scale = min(1280.0 / w, 720.0 / h, 1.0)
    dw, dh = int(round(w * scale)), int(round(h * scale))
    win2 = "PHASE 2: Blind GT - Click midpoint between 2 feet OR press 'x' if non-play"
    state = {"mx": dw // 2, "my": dh // 2, "click": None}

    def on_mouse2(event, x, y, flags, param):
        state["mx"], state["my"] = x, y
        if event == cv2.EVENT_LBUTTONDOWN and y >= 0:
            state["click"] = (x / scale, y / scale)

    cv2.namedWindow(win2, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win2, on_mouse2)

    cache_frm = {}
    labeled = {}
    i = 0
    while 0 <= i < len(samples):
        row = samples[i]
        fid = row["frame_id"]
        if abs(fid - row["time_s"] * src_fps) > max(5.0, src_fps * 0.5):
            vid_fid = int(round(row["time_s"] * src_fps))
        else:
            vid_fid = fid
        if fid not in cache_frm:
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(max(vid_fid, 0), max(total_vid_frames - 1, 0)))
            ok, frm = cap.read()
            if not ok:
                i += 1
                continue
            cache_frm[fid] = frm
        orig = cache_frm[fid]
        prev = labeled.get(fid)
        state["click"] = (prev["gt_u"], prev["gt_v"]) if (prev and prev["gt_is_play"]) else None

        while True:
            vis = cv2.resize(orig, (dw, dh), interpolation=cv2.INTER_AREA)
            cv2.rectangle(vis, (0, 0), (dw, 42), (24, 34, 28), -1)
            msg = f"[{i+1}/{len(samples)}] t={row['time_s']:.1f}s | CLICK giua 2 chan + Enter | x: Replay/Idle/Cut | s: Skip | b: Back | q: Done"
            cv2.putText(vis, msg, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 250, 240), 1, cv2.LINE_AA)
            if state["click"] is not None:
                px, py = int(round(state["click"][0] * scale)), int(round(state["click"][1] * scale))
                cv2.circle(vis, (px, py), 6, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(vis, (px, py), 4, (60, 255, 80), -1, cv2.LINE_AA)
            draw_loupe(vis, orig, state["mx"], state["my"], scale, top_bar=42)
            cv2.imshow(win2, vis)
            k = cv2.waitKey(25) & 0xFF
            if k in (13, 32) and state["click"] is not None:
                gu, gv = state["click"]
                gm = cv2.perspectiveTransform(np.array([[[gu, gv]]], dtype=np.float64), H_gt_i2c)[0, 0]
                gx, gy = float(gm[0]), float(gm[1])
                rec = {
                    "frame_id": fid,
                    "time_s": round(row["time_s"], 4),
                    "gt_is_play": 1,
                    "gt_X_m": round(gx, 4),
                    "gt_Y_m": round(gy, 4),
                    "gt_u": round(gu, 2),
                    "gt_v": round(gv, 2),
                    "tv3_valid": int(row["is_valid"]),
                    "tv3_X_m": round(row["X_m"], 4) if row["is_valid"] else "",
                    "tv3_Y_m": round(row["Y_m"], 4) if row["is_valid"] else "",
                    "tv3_reason": row["reason"],
                }
                if row["is_valid"]:
                    rec["dx_cm"] = round(100.0 * (row["X_m"] - gx), 2)
                    rec["dy_cm"] = round(100.0 * (row["Y_m"] - gy), 2)
                    rec["err_cm"] = round(100.0 * math.hypot(row["X_m"] - gx, row["Y_m"] - gy), 2)
                else:
                    rec["dx_cm"] = rec["dy_cm"] = rec["err_cm"] = ""
                labeled[fid] = rec
                i += 1
                break
            elif k == ord("x"):
                labeled[fid] = {
                    "frame_id": fid,
                    "time_s": round(row["time_s"], 4),
                    "gt_is_play": 0,
                    "gt_X_m": "",
                    "gt_Y_m": "",
                    "gt_u": "",
                    "gt_v": "",
                    "tv3_valid": int(row["is_valid"]),
                    "tv3_X_m": round(row["X_m"], 4) if row["is_valid"] else "",
                    "tv3_Y_m": round(row["Y_m"], 4) if row["is_valid"] else "",
                    "tv3_reason": row["reason"],
                    "dx_cm": "",
                    "dy_cm": "",
                    "err_cm": "",
                }
                i += 1
                break
            elif k == ord("s"):
                labeled.pop(fid, None)
                i += 1
                break
            elif k == ord("b"):
                i = max(0, i - 1)
                break
            elif k in (ord("q"), 27):
                i = len(samples)
                break

    cv2.destroyAllWindows()
    cap.release()

    rows_out = sorted(labeled.values(), key=lambda d: d["frame_id"])
    if not rows_out:
        raise SystemExit("Chua co frame nao duoc cham.")

    ann_dir = Path("tv4_heatmap_eval/annotations")
    eval_dir = Path("tv4_heatmap_eval/eval")
    ann_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    # 1. File GT sach dung chuan eval_accuracy.py (chi gom cac frame active-play)
    gt_eval_csv = ann_dir / f"gt_{args.match_id}.csv"
    play_rows = [r for r in rows_out if r["gt_is_play"] == 1]
    with open(gt_eval_csv, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["frame_id", "time_s", "gt_X_m", "gt_Y_m"])
        wr.writeheader()
        for r in play_rows:
            wr.writerow({k: r[k] for k in ("frame_id", "time_s", "gt_X_m", "gt_Y_m")})

    # 2. File log chi tiet day du (de phan tich lai bat ky luc nao)
    detail_csv = eval_dir / f"gt_{args.match_id}_full_audit.csv"
    with open(detail_csv, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        wr.writeheader()
        wr.writerows(rows_out)

    # 3. Tong hop KPI
    matched = [r for r in play_rows if r["tv3_valid"] == 1 and r["err_cm"] != ""]
    errs = np.array([float(r["err_cm"]) for r in matched], dtype=float)
    dxs = np.array([float(r["dx_cm"]) for r in matched], dtype=float)
    dys = np.array([float(r["dy_cm"]) for r in matched], dtype=float)

    cell_tot = cell_ok = 0
    for r in matched:
        gc = grid_cell(float(r["gt_X_m"]), float(r["gt_Y_m"]))
        tc = grid_cell(float(r["tv3_X_m"]), float(r["tv3_Y_m"]))
        if gc is not None:
            cell_tot += 1
            if gc == tc:
                cell_ok += 1

    # Confusion counts tren tap phan tang
    tp = sum(1 for r in rows_out if r["tv3_valid"] == 1 and r["gt_is_play"] == 1)
    fp = sum(1 for r in rows_out if r["tv3_valid"] == 1 and r["gt_is_play"] == 0)
    tn = sum(1 for r in rows_out if r["tv3_valid"] == 0 and r["gt_is_play"] == 0)
    fn = sum(1 for r in rows_out if r["tv3_valid"] == 0 and r["gt_is_play"] == 1)

    report = {
        "match_id": args.match_id,
        "gt_method": "independent_8pt_H_gt_blind_foot_midpoint",
        "tv1_homography_vs_H_gt": tv1_metrics,
        "end_to_end_tv3_vs_gt": {
            "n_matched": int(len(matched)),
            "mean_cm": round(float(errs.mean()), 2) if errs.size else None,
            "median_cm": round(float(np.median(errs)), 2) if errs.size else None,
            "p90_cm": round(float(np.percentile(errs, 90)), 2) if errs.size else None,
            "p95_cm": round(float(np.percentile(errs, 95)), 2) if errs.size else None,
            "rmse_cm": round(float(np.sqrt(np.mean(errs ** 2))), 2) if errs.size else None,
            "max_cm": round(float(errs.max()), 2) if errs.size else None,
            "bias_dx_cm": round(float(dxs.mean()), 2) if dxs.size else None,
            "bias_dy_cm": round(float(dys.mean()), 2) if dys.size else None,
            "grid_3x3_acc_pct": round(100.0 * cell_ok / max(cell_tot, 1), 2),
            "grid_3x3_n": int(cell_tot),
        },
        "filter_audit_stratified": {
            "TP_kept_play": tp,
            "FP_kept_nonplay": fp,
            "TN_rej_nonplay": tn,
            "FN_rej_play": fn,
            "kept_purity_pct": round(100.0 * tp / max(tp + fp, 1), 2),
            "rejected_true_nonplay_pct": round(100.0 * tn / max(tn + fn, 1), 2),
        },
    }
    rep_json = eval_dir / f"gt_{args.match_id}_report.json"
    rep_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. Montage 8 mau (green = GT tay, cyan = TV3)
    if matched:
        picks = [matched[int(k)] for k in np.linspace(0, len(matched) - 1, min(8, len(matched)), dtype=int)]
        tiles = []
        for r in picks:
            frm = cache_frm[r["frame_id"]].copy()
            gu, gv = float(r["gt_u"]), float(r["gt_v"])
            tv_p = cv2.perspectiveTransform(
                np.array([[[float(r["tv3_X_m"]), float(r["tv3_Y_m"]) + y_off]]], dtype=np.float64), H_tv1_c2i
            )[0, 0]
            tu, tv = float(tv_p[0]), float(tv_p[1])
            cx, cy = int(round(0.5 * (gu + tu))), int(round(0.5 * (gv + tv)))
            hw, hh = int(round(w * 0.14)), int(round(h * 0.22))
            pad = cv2.copyMakeBorder(frm, hh, hh, hw, hw, cv2.BORDER_CONSTANT, value=(20, 20, 20))
            cv2.circle(pad, (int(round(gu)) + hw, int(round(gv)) + hh), 6, (0, 0, 0), -1)
            cv2.circle(pad, (int(round(gu)) + hw, int(round(gv)) + hh), 4, (60, 255, 80), -1)
            cv2.circle(pad, (int(round(tu)) + hw, int(round(tv)) + hh), 6, (0, 0, 0), -1)
            cv2.circle(pad, (int(round(tu)) + hw, int(round(tv)) + hh), 4, (255, 240, 60), -1)
            tile = cv2.resize(pad[cy:cy + 2 * hh, cx:cx + 2 * hw], (320, 250))
            cv2.putText(tile, f"f={r['frame_id']} err={r['err_cm']:.1f}cm", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(tile)
        while len(tiles) < 8:
            tiles.append(np.zeros((250, 320, 3), dtype=np.uint8))
        cv2.imwrite(str(eval_dir / f"gt_{args.match_id}_montage.jpg"),
                    np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:8])]),
                    [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    print("\n=== TONG KET KIEM CHUNG DOC LAP (CHUAN BAO CAO) ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"GT CSV : {gt_eval_csv}")
    print(f"Audit  : {detail_csv}")
    print(f"Report : {rep_json}")


if __name__ == "__main__":
    main()
