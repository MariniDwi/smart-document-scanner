"""
Tahapan:
  1. Preprocessing   : grayscale -> CLAHE -> Gaussian blur -> Canny -> closing
  2. Deteksi dokumen : kontur -> convex hull -> approxPolyDP -> validasi 4 sudut
  3. Perspective     : getPerspectiveTransform + warpPerspective
  4. Enhancement     : normalisasi pencahayaan -> denoise -> gamma -> unsharp mask
"""

import io

import cv2
import numpy as np
from PIL import Image, ImageOps

MAX_INPUT_SIDE = 4000    # sisi terpanjang foto input (batas memori)
MAX_OUTPUT_SIDE = 3500   # sisi terpanjang hasil scan
DETECT_SIDE = 1000       # deteksi dilakukan pada versi kecil
MIN_AREA_FRAC = 0.10     # luas minimum dokumen terhadap luas foto
PAPER_TARGET = 250       # kecerahan kertas pada mode Enhanced
TRIM_PCT = 0.5           # pangkas tepi hasil warp (%)

MODES = ["Original", "Enhanced", "Black & White"]
METHODS = ["Usulan", "Baseline"]
CORNER_TAGS = ["TL", "TR", "BR", "BL"]


# ==========================================
# 1. INPUT / UTILITAS
# ==========================================

def load_image(file_bytes):
    """Mengembalikan (array RGB, pesan_error)."""
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(file_bytes))).convert("RGB")
    except Exception as exc:
        return None, f"Gambar tidak dapat dibaca: {exc}"
    w, h = img.size
    if w < 100 or h < 100:
        return None, "Gambar terlalu kecil (minimal 100 x 100 piksel)."
    if max(w, h) > MAX_INPUT_SIDE:
        r = MAX_INPUT_SIDE / max(w, h)
        img = img.resize((round(w * r), round(h * r)), Image.LANCZOS)
    return np.array(img), None


def fit_display(img, max_side=1400):
    """Memperkecil gambar hanya untuk ditampilkan."""
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def order_points(points):
    """Urutan TL, TR, BR, BL: urut sudut terhadap pusat, mulai dari x+y terkecil."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0).astype(np.float32)


def polygon_area(q):
    return float(abs(cv2.contourArea(np.asarray(q, np.float32).reshape(-1, 1, 2))))


def side_lengths(q):
    tl, tr, br, bl = q
    return (float(np.linalg.norm(tr - tl)), float(np.linalg.norm(br - bl)),
            float(np.linalg.norm(bl - tl)), float(np.linalg.norm(br - tr)))  # atas, bawah, kiri, kanan


def interior_angles(q):
    out = []
    for i in range(4):
        v1, v2 = q[i - 1] - q[i], q[(i + 1) % 4] - q[i]
        c = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        out.append(float(np.degrees(np.arccos(np.clip(c, -1, 1)))))
    return out


# ==========================================
# 2. PREPROCESSING
# ==========================================

def preprocess_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 120)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
    return gray, enhanced, blurred, closed


def hsv_mask(image):
    """HSV thresholding rentang tetap: kertas = saturasi rendah + kecerahan tinggi."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array([0, 0, 80]), np.array([180, 85, 255]))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8), iterations=2)


def otsu_mask(gray):
    """Otsu: ambang dihitung dari histogram foto itu sendiri (kertas lebih terang dari latar)."""
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    _, m = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))


# ==========================================
# 3. DETEKSI DOKUMEN
# ==========================================

def check_quad(quad, shape):
    """Validasi bentuk: luas, convex, sudut dalam, dan proporsi. Mengembalikan (valid, info)."""
    h, w = shape[:2]
    q = order_points(quad)
    area = polygon_area(q) / (h * w)
    convex = bool(cv2.isContourConvex(q.reshape(-1, 1, 2)))
    angs = interior_angles(q)
    top, bottom, left, right = side_lengths(q)
    aspect = max(top, bottom) / max(left, right, 1e-6)
    info = {"luas": round(area, 3), "convex": convex,
            "sudut_min": round(min(angs), 1), "sudut_maks": round(max(angs), 1),
            "rasio": round(aspect, 2)}
    valid = (MIN_AREA_FRAC <= area <= 0.98 and convex
             and min(angs) >= 50 and max(angs) <= 130 and 0.25 <= aspect <= 4.0)
    return valid, info


def contour_to_quad(contour):
    """Convex hull menutup lekukan akibat noise tepi; approxPolyDP menyederhanakan ke 4 titik."""
    hull = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)
    for eps in (0.02, 0.04):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)
    return None


def find_quad(binary, shape, retrieval):
    """Memeriksa 10 kontur terbesar berurutan; yang pertama lolos validasi dipakai."""
    contours = cv2.findContours(binary.copy(), retrieval, cv2.CHAIN_APPROX_SIMPLE)[-2]
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
    rows = []
    for i, c in enumerate(contours):
        quad = contour_to_quad(c)
        if quad is None:
            rows.append({"kontur": i + 1, "keterangan": "tidak bisa disederhanakan ke 4 titik", "valid": False})
            continue
        ok, info = check_quad(quad, shape)
        rows.append({"kontur": i + 1, **info, "valid": ok})
        if ok:
            return quad, rows
    return None, rows


def baseline_quad(mask, shape):
    """Versi awal: HSV tetap + kontur terbesar, tanpa validasi tambahan."""
    h, w = shape[:2]
    contours = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.15 * h * w:
        return None
    approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
    if len(approx) == 4 and cv2.isContourConvex(approx):
        return approx.reshape(4, 2).astype(np.float32)
    return None


def detect_document(image, method="Usulan"):
    """
    method="Usulan"  : Canny + kontur tervalidasi; cadangan Otsu bila gagal.
    method="Baseline": HSV tetap + kontur terbesar (versi awal).
    """
    H, W = image.shape[:2]
    scale = min(1.0, DETECT_SIDE / max(H, W))
    small = (cv2.resize(image, (round(W * scale), round(H * scale)), interpolation=cv2.INTER_AREA)
             if scale < 1 else image.copy())
    gray, clahe, blurred, edges = preprocess_image(small)
    hsv, otsu = hsv_mask(small), otsu_mask(gray)

    rows, used = [], None
    if method == "Baseline":
        quad = baseline_quad(hsv, small.shape)
        used = "HSV tetap + kontur terbesar" if quad is not None else None
    else:
        quad, rows = find_quad(edges, small.shape, cv2.RETR_LIST)
        used = "Canny + kontur" if quad is not None else None
        if quad is None:
            quad, rows = find_quad(otsu, small.shape, cv2.RETR_EXTERNAL)
            used = "Otsu (cadangan)" if quad is not None else None

    corners = None
    if quad is not None:
        corners = order_points(quad / scale)
        corners[:, 0] = np.clip(corners[:, 0], 0, W - 1)
        corners[:, 1] = np.clip(corners[:, 1], 0, H - 1)

    return {"corners": corners, "used": used, "rows": rows, "small": small, "scale": scale,
            "stages": {"Grayscale": gray, "CLAHE": clahe, "Gaussian Blur": blurred,
                       "Canny + Closing": edges, "Mask HSV (tetap)": hsv, "Mask Otsu": otsu}}


# ==========================================
# 4. PERSPECTIVE CORRECTION
# ==========================================

def validate_corners(points, shape):
    """Transformasi hanya dijalankan jika koordinat sudut valid."""
    h, w = shape[:2]
    pts = np.asarray(points, dtype=np.float32)
    if pts.shape != (4, 2) or not np.all(np.isfinite(pts)):
        return False, "Koordinat sudut tidak valid."
    q = order_points(pts)
    if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
        return False, "Keempat sudut membentuk bidang cekung / bersilangan. Periksa posisi titik."
    if polygon_area(q) < 0.02 * h * w:
        return False, "Area dokumen terlalu kecil (< 2% foto)."
    top, bottom, left, right = side_lengths(q)
    if min(top, bottom, left, right) < 20:
        return False, "Ada sisi dokumen yang terlalu pendek."
    return True, ""


def perspective_transform(image, points, max_side=MAX_OUTPUT_SIDE):
    rect = order_points(points)
    top, bottom, left, right = side_lengths(rect)
    width, height = int(round(max(top, bottom))), int(round(max(left, right)))
    if width < 2 or height < 2:
        return np.array([])
    if max(width, height) > max_side:  # batasi hanya bila melebihi batas memori
        s = max_side / max(width, height)
        width, height = max(2, round(width * s)), max(2, round(height * s))
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype="float32")
    matrix = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, matrix, (width, height),
                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def trim_edges(image, pct=TRIM_PCT):
    h, w = image.shape[:2]
    dx, dy = round(w * pct / 100), round(h * pct / 100)
    return image[dy:h - dy, dx:w - dx] if (w - 2 * dx >= 50 and h - 2 * dy >= 50) else image


# ==========================================
# 5. ENHANCEMENT
# ==========================================

def estimate_background(channel):
    """
    Estimasi pencahayaan kertas: morphological closing dengan kernel besar (~10% sisi)
    menghapus tulisan gelap, lalu Gaussian blur menghaluskannya. Dihitung pada
    resolusi kecil agar cepat. Nilainya dibatasi >= 50% kecerahan kertas agar
    blok gelap besar tidak ikut "diputihkan".
    """
    h, w = channel.shape
    s = min(1.0, 600.0 / max(h, w))
    small = cv2.resize(channel, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else channel
    k = max(15, int(0.10 * min(small.shape))) | 1
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.GaussianBlur(bg, (0, 0), k / 2.0)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    return np.maximum(bg, 0.5 * np.percentile(bg, 90))


def enhance_color(rgb, gamma=1.4, sharpness=0.8, stages=None):
    """
    Enhanced (tetap berwarna): proses hanya kanal L pada ruang warna Lab.
    1) Normalisasi pencahayaan : L / latar * PAPER_TARGET  -> bayangan hilang, kertas bersih
    2) Denoise bilateral       : meredam noise kertas tanpa menghaluskan tepi huruf
    3) Koreksi gamma           : out = 255 * (L/255)^gamma -> tinta lebih pekat, kertas tetap putih
    4) Unsharp mask            : out = (1+a)*L - a*blur(L)  -> tulisan tajam
    (Gamma dan unsharp ikut memperbesar noise; karena itu denoise dilakukan lebih dulu.)
    CLAHE sengaja tidak dipakai di sini: pada kertas yang sudah rata, CLAHE
    memperbesar tekstur dan noise kertas (diuji, lihat laporan).
    """
    L, a, b = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB))
    bg = estimate_background(L)
    norm = np.clip(L.astype(np.float32) / bg * PAPER_TARGET, 0, 255).astype(np.uint8)
    denoised = cv2.bilateralFilter(norm, 5, 15, 5)
    lut = (255.0 * (np.arange(256) / 255.0) ** gamma).astype(np.uint8)
    contrast = cv2.LUT(denoised, lut)
    blur = cv2.GaussianBlur(contrast, (0, 0), 1.2)
    sharp = cv2.addWeighted(contrast, 1 + sharpness, blur, -sharpness, 0)
    if stages is not None:
        stages.update({"1. Kanal L (Lab)": L, "2. Estimasi latar": np.clip(bg, 0, 255).astype(np.uint8),
                       "3. Normalisasi pencahayaan": norm, "4. Denoise bilateral": denoised,
                       "5. Koreksi gamma": contrast, "6. Unsharp mask": sharp})
    return cv2.cvtColor(cv2.merge([sharp, a, b]), cv2.COLOR_LAB2RGB)


def enhance_document(image, mode, gamma=1.4, sharpness=0.8):
    if mode == "Original":
        return image
    if mode == "Enhanced":
        return enhance_color(image, gamma, sharpness)
    if mode == "Black & White":  # grayscale murni, tanpa threshold
        return cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    raise ValueError(f"Mode tidak dikenal: {mode}")


# ==========================================
# 6. EKSPOR & VISUALISASI
# ==========================================

def encode_image(rgb, mode, fmt):
    pil = Image.fromarray(rgb)
    buf = io.BytesIO()
    if fmt == "PNG":
        pil.save(buf, "PNG")
        return buf.getvalue(), "image/png", "png"
    if fmt == "JPG":
        pil.save(buf, "JPEG", quality=95, subsampling=0)
        return buf.getvalue(), "image/jpeg", "jpg"
    dpi = max(72.0, max(pil.size) / 11.69)  # sisi terpanjang = A4; rasio halaman = rasio gambar
    (pil.convert("L") if mode == "Black & White" else pil).save(buf, "PDF", resolution=dpi, quality=95)
    return buf.getvalue(), "application/pdf", "pdf"


def draw_corners(image, corners, color=(0, 255, 0), max_side=1200, tags=True):
    disp = fit_display(image, max_side)
    s = disp.shape[1] / image.shape[1]
    out = disp.copy()
    t = max(2, round(max(out.shape[:2]) / 350))
    pts = (order_points(corners) * s).astype(np.int32)
    cv2.polylines(out, [pts.reshape(-1, 1, 2)], True, color, t, cv2.LINE_AA)
    for i, (x, y) in enumerate(pts):
        cv2.circle(out, (int(x), int(y)), t * 3, (255, 60, 60), -1, cv2.LINE_AA)
        if tags:
            cv2.putText(out, CORNER_TAGS[i], (int(x) + t * 4, int(y) - t * 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35 + 0.12 * t, (255, 230, 0), max(1, t // 2 + 1), cv2.LINE_AA)
    return out


def visualize_contours(image, binary):
    """10 kontur terbesar dari peta biner/tepi (untuk debugging)."""
    contours = cv2.findContours(binary.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2]
    out = image.copy()
    for i, c in enumerate(sorted(contours, key=cv2.contourArea, reverse=True)[:10]):
        color = (int(50 + i * 20), 255 - i * 20, 50 + i * 10)
        cv2.drawContours(out, [c], -1, color, 2)
        x, y, _, _ = cv2.boundingRect(c)
        cv2.putText(out, str(i + 1), (x, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return out