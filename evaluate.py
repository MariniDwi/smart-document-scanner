"""
evaluate.py - membandingkan deteksi sudut Baseline vs Usulan terhadap ground truth manual.

Ground truth dibuat lewat aplikasi (Mode PCD -> tab 3 -> "Simpan sudut ini sebagai ground truth")
setelah sudut dikoreksi manual. Pemakaian:

    python evaluate.py <folder_gambar_uji> [--gt eval/ground_truth.csv] [--out eval/results]

Keluaran: results.csv (per gambar), ringkasan di layar, dan gambar overlay di <out>/figures/.
Metrik:
  - Error sudut (%) : rata-rata jarak 4 sudut terhadap ground truth / panjang diagonal gambar x 100
  - IoU             : irisan/gabungan luas segi empat hasil vs ground truth
  - Sukses          : terdeteksi DAN IoU >= SUCCESS_IOU (ambang ditetapkan sendiri; sebutkan di laporan)
  - Waktu (ms)      : lama deteksi
"""

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

import scanner as sc

SUCCESS_IOU = 0.90


def quad_iou(a, b, shape):
    ma, mb = np.zeros(shape[:2], np.uint8), np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(ma, np.round(a).astype(np.int32), 255)
    cv2.fillConvexPoly(mb, np.round(b).astype(np.int32), 255)
    union = cv2.countNonZero(cv2.bitwise_or(ma, mb))
    return cv2.countNonZero(cv2.bitwise_and(ma, mb)) / max(union, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--gt", default="eval/ground_truth.csv")
    ap.add_argument("--out", default="eval/results")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    with open(args.gt, newline="", encoding="utf-8") as f:
        gt_rows = list(csv.reader(f))[1:]

    results = []
    for row in gt_rows:
        path = Path(args.folder) / row[0]
        if not path.exists():
            print(f"[lewati] {row[0]} tidak ada di {args.folder}")
            continue
        image, err = sc.load_image(path.read_bytes())
        if err:
            print(f"[lewati] {row[0]}: {err}")
            continue
        h, w = image.shape[:2]
        gt = sc.order_points(np.array(row[1:], np.float32).reshape(4, 2) * [w - 1, h - 1])
        diag = float(np.hypot(w, h))

        for method in sc.METHODS:
            t0 = time.perf_counter()
            det = sc.detect_document(image, method)
            ms = (time.perf_counter() - t0) * 1000
            c = det["corners"]
            rec = {"gambar": row[0], "metode": method, "terdeteksi": c is not None,
                   "error_sudut_%": "", "iou": "", "sukses": False, "waktu_ms": round(ms, 1)}
            vis = sc.draw_corners(image, gt, color=(0, 120, 255), tags=False)  # biru = ground truth
            if c is not None:
                rec["error_sudut_%"] = round(float(np.linalg.norm(c - gt, axis=1).mean()) / diag * 100, 3)
                rec["iou"] = round(quad_iou(c, gt, image.shape), 4)
                rec["sukses"] = rec["iou"] >= SUCCESS_IOU
                s = vis.shape[1] / w
                cv2.polylines(vis, [(c * s).astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 3, cv2.LINE_AA)
            cv2.imwrite(str(out / "figures" / f"{Path(row[0]).stem}_{method}.jpg"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
            results.append(rec)

    if not results:
        print("Tidak ada gambar yang dievaluasi.")
        return
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        wr.writeheader()
        wr.writerows(results)

    print(f"\nRingkasan ({len(results) // len(sc.METHODS)} gambar; sukses = IoU >= {SUCCESS_IOU}; "
          "biru = ground truth, hijau = hasil di figures/)")
    print(f"{'metode':10s} {'terdeteksi':>10s} {'sukses':>8s} {'err median %':>13s} {'err rata2 %':>12s} {'IoU median':>11s} {'waktu rata2 ms':>15s}")
    for m in sc.METHODS:
        r = [x for x in results if x["metode"] == m]
        det_ok = [x for x in r if x["terdeteksi"]]
        med = lambda k: f"{np.median([x[k] for x in det_ok]):.3f}" if det_ok else "-"
        avg = f"{np.mean([x['error_sudut_%'] for x in det_ok]):.3f}" if det_ok else "-"
        print(f"{m:10s} {len(det_ok):>5d}/{len(r):<4d} {sum(x['sukses'] for x in r):>4d}/{len(r):<3d} "
              f"{med('error_sudut_%'):>13s} {avg:>12s} {med('iou'):>11s} {np.mean([x['waktu_ms'] for x in r]):>15.1f}")


if __name__ == "__main__":
    main()