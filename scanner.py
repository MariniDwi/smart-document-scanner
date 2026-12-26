"""
scanner.py - Smart Document Scanner

Tahapan:
1. Input          : Membaca gambar, koreksi orientasi, pembatasan resolusi.
2. Preprocessing  : Grayscale, CLAHE, Gaussian Blur, Canny, Closing.
3. Detection      : HSV Baseline / Canny + Otsu fallback.
4. Validation    : Convex hull, approxPolyDP, validasi empat sudut.
5. Perspective    : Meluruskan dan memotong dokumen.
6. Enhancement    : Original / Enhanced Color / Black & White.
7. Export         : PNG, JPG, PDF.
"""

import io

import cv2
import numpy as np
from PIL import Image, ImageOps


# ==========================================
# 0. KONFIGURASI
# ==========================================

MAX_INPUT_SIDE = 4000
MAX_OUTPUT_SIDE = 3500
DETECT_SIDE = 1000

MIN_AREA_FRAC = 0.10

PAPER_TARGET = 250
TRIM_PCT = 0.5

MODES = ["Original", "Enhanced", "Black & White"]
METHODS = ["Usulan", "Baseline"]
CORNER_TAGS = ["TL", "TR", "BR", "BL"]


# Parameter B&W (gaya hasil scan: kertas putih, tinta gelap)
BW_SIDE = 2000            # sisi panjang kerja/keluaran minimal
BW_DENOISE = 3            # kekuatan non-local means
BW_BG_FRAC = 0.022        # ukuran kernel estimasi latar (fraksi sisi pendek)
BW_NOISE_FLOOR = 0.032     # kegelapan di bawah ini dianggap kertas (putih)
BW_MIN_INK = 0.125         # makin kecil, tulisan tipis makin gelap
BW_LOCAL_INK = 0.75       # penyesuaian terhadap tinta di sekitarnya
BW_GAMMA = 1.05
BW_SHARPNESS = 0.45
BW_SPECK_AREA = 15        # gumpalan lebih kecil dari ini dibuang (piksel)
BW_SPECK_PEAK = 0.20      # gumpalan tanpa inti gelap dibuang


# ==========================================
# 1. INPUT / UTILITAS
# ==========================================

def load_image(file_bytes):
    """Membaca gambar dan mengembalikan array RGB."""

    try:
        img = ImageOps.exif_transpose(
            Image.open(io.BytesIO(file_bytes))
        ).convert("RGB")

    except Exception as exc:
        return None, f"Gambar tidak dapat dibaca: {exc}"

    w, h = img.size

    if w < 100 or h < 100:
        return None, "Gambar terlalu kecil (minimal 100 x 100 piksel)."

    if max(w, h) > MAX_INPUT_SIDE:
        scale = MAX_INPUT_SIDE / max(w, h)

        img = img.resize(
            (round(w * scale), round(h * scale)),
            Image.LANCZOS
        )

    return np.array(img), None


def fit_display(img, max_side=1400):
    """Memperkecil gambar hanya untuk tampilan."""

    h, w = img.shape[:2]
    scale = max_side / max(h, w)

    if scale >= 1:
        return img

    return cv2.resize(
        img,
        (round(w * scale), round(h * scale)),
        interpolation=cv2.INTER_AREA
    )


def order_points(points):
    """Mengurutkan titik TL, TR, BR, BL."""

    pts = np.asarray(
        points,
        dtype=np.float32
    ).reshape(4, 2)

    center = pts.mean(axis=0)

    pts = pts[
        np.argsort(
            np.arctan2(
                pts[:, 1] - center[1],
                pts[:, 0] - center[0]
            )
        )
    ]

    return np.roll(
        pts,
        -int(np.argmin(pts.sum(axis=1))),
        axis=0
    ).astype(np.float32)


def polygon_area(q):
    return float(
        abs(
            cv2.contourArea(
                np.asarray(q, np.float32).reshape(-1, 1, 2)
            )
        )
    )


def side_lengths(q):

    tl, tr, br, bl = q

    return (
        float(np.linalg.norm(tr - tl)),
        float(np.linalg.norm(br - bl)),
        float(np.linalg.norm(bl - tl)),
        float(np.linalg.norm(br - tr))
    )


def interior_angles(q):

    out = []

    for i in range(4):

        v1 = q[i - 1] - q[i]
        v2 = q[(i + 1) % 4] - q[i]

        cosine = np.dot(v1, v2) / (
            np.linalg.norm(v1) *
            np.linalg.norm(v2) + 1e-9
        )

        angle = np.degrees(
            np.arccos(np.clip(cosine, -1, 1))
        )

        out.append(float(angle))

    return out


# ==========================================
# 2. PREPROCESSING
# ==========================================

def preprocess_image(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    blurred = cv2.GaussianBlur(
        enhanced,
        (5, 5),
        0
    )

    edges = cv2.Canny(
        blurred,
        40,
        120
    )

    kernel = np.ones(
        (5, 5),
        np.uint8
    )

    closed = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    return gray, enhanced, blurred, closed


def hsv_mask(image):
    """Mask berdasarkan saturasi rendah dan kecerahan tinggi."""

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2HSV
    )

    mask = cv2.inRange(
        hsv,
        np.array([0, 0, 80]),
        np.array([180, 85, 255])
    )

    kernel = np.ones(
        (11, 11),
        np.uint8
    )

    return cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )


def otsu_mask(gray):
    """Segmentasi otomatis menggunakan Otsu."""

    blur = cv2.GaussianBlur(
        gray,
        (7, 7),
        0
    )

    _, mask = cv2.threshold(
        blur,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (15, 15)
    )

    open_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (9, 9)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        close_kernel
    )

    return cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        open_kernel
    )


# ==========================================
# 3. DETEKSI DOKUMEN
# ==========================================

def check_quad(quad, shape):
    """Validasi bentuk kandidat dokumen."""

    h, w = shape[:2]

    q = order_points(quad)

    area = polygon_area(q) / (h * w)

    convex = bool(
        cv2.isContourConvex(
            q.reshape(-1, 1, 2)
        )
    )

    angles = interior_angles(q)

    top, bottom, left, right = side_lengths(q)

    aspect = max(top, bottom) / max(left, right, 1e-6)

    info = {
        "luas": round(area, 3),
        "convex": convex,
        "sudut_min": round(min(angles), 1),
        "sudut_maks": round(max(angles), 1),
        "rasio": round(aspect, 2)
    }

    valid = (
        MIN_AREA_FRAC <= area <= 0.98
        and convex
        and min(angles) >= 50
        and max(angles) <= 130
        and 0.25 <= aspect <= 4.0
    )

    return valid, info


def contour_to_quad(contour):
    """Mengubah kontur menjadi kandidat empat sudut."""

    hull = cv2.convexHull(contour)

    perimeter = cv2.arcLength(
        hull,
        True
    )

    for epsilon in (0.02, 0.04):

        approx = cv2.approxPolyDP(
            hull,
            epsilon * perimeter,
            True
        )

        if len(approx) == 4:

            return approx.reshape(
                4, 2
            ).astype(np.float32)

    return None


def find_quad(binary, shape, retrieval):

    contours = cv2.findContours(
        binary.copy(),
        retrieval,
        cv2.CHAIN_APPROX_SIMPLE
    )[-2]

    contours = sorted(
        contours,
        key=cv2.contourArea,
        reverse=True
    )[:10]

    rows = []

    for i, contour in enumerate(contours):

        quad = contour_to_quad(contour)

        if quad is None:

            rows.append({
                "kontur": i + 1,
                "keterangan": "Tidak bisa disederhanakan ke 4 titik",
                "valid": False
            })

            continue

        valid, info = check_quad(
            quad,
            shape
        )

        rows.append({
            "kontur": i + 1,
            **info,
            "valid": valid
        })

        if valid:
            return quad, rows

    return None, rows


def paper_quad(image):
    """
    Kandidat kertas utuh: area saturasi rendah dan tidak gelap.
    Tidak terganggu garis tabel di dalam kertas.
    """

    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    # Saturasi rendah memisahkan kertas dari meja berwarna;
    # batas kecerahan longgar hanya membuang benda gelap
    _, plain = cv2.threshold(
        hsv[:, :, 1], 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )
    bright = cv2.inRange(hsv[:, :, 2], 80, 255)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(bright & plain, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )[-2]

    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)
    quad = contour_to_quad(contour)

    if quad is None or not check_quad(quad, image.shape)[0]:
        return None

    # Tolak jika mask hanya mengisi sebagian kecil segi empat
    fill = cv2.contourArea(contour) / max(polygon_area(order_points(quad)), 1)

    return expand_to_contour(quad, contour) if fill >= 0.9 else None


def expand_to_contour(quad, contour):
    """
    Menggeser tiap sisi keluar sampai menutupi kontur, supaya
    tepi kertas yang agak melengkung tidak terpotong.
    """

    q = order_points(quad)
    pts = contour.reshape(-1, 2).astype(np.float32)
    center = q.mean(axis=0)
    lines = []

    for i in range(4):

        p1, p2 = q[i], q[(i + 1) % 4]
        d = (p2 - p1) / np.linalg.norm(p2 - p1)
        n = np.array([d[1], -d[0]], np.float32)

        if np.dot(p1 - center, n) < 0:
            n = -n

        dist = (pts - p1) @ n
        along = (pts - p1) @ d / np.linalg.norm(p2 - p1)

        # Hanya titik di dekat sisi ini; benda menempel diabaikan
        near = (
            (along > 0.02) & (along < 0.98)
            & (np.abs(dist) < 0.03 * np.linalg.norm(p2 - p1))
        )
        shift = max(0.0, float(np.percentile(dist[near], 85))) if near.any() else 0.0
        lines.append((p1 + n * shift, d))

    corners = []

    for i in range(4):

        (a, u), (b, v) = lines[i - 1], lines[i]
        cross = u[0] * v[1] - u[1] * v[0]

        if abs(cross) < 1e-6:
            return q

        t = ((b - a)[0] * v[1] - (b - a)[1] * v[0]) / cross
        corners.append(a + t * u)

    return np.array(corners, np.float32)


def baseline_quad(mask, shape):

    h, w = shape[:2]

    contours = cv2.findContours(
        mask.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )[-2]

    if not contours:
        return None

    contour = max(
        contours,
        key=cv2.contourArea
    )

    if cv2.contourArea(contour) < 0.15 * h * w:
        return None

    approx = cv2.approxPolyDP(
        contour,
        0.02 * cv2.arcLength(contour, True),
        True
    )

    if len(approx) == 4 and cv2.isContourConvex(approx):

        return approx.reshape(
            4, 2
        ).astype(np.float32)

    return None


def detect_document(image, method="Usulan"):
    """
    Usulan:
    Canny + validasi kontur, Otsu sebagai cadangan.

    Baseline:
    HSV tetap + kontur terbesar.
    """

    H, W = image.shape[:2]

    scale = min(
        1.0,
        DETECT_SIDE / max(H, W)
    )

    if scale < 1:

        small = cv2.resize(
            image,
            (round(W * scale), round(H * scale)),
            interpolation=cv2.INTER_AREA
        )

    else:
        small = image.copy()

    gray, clahe, blurred, edges = preprocess_image(small)

    hsv = hsv_mask(small)
    otsu = otsu_mask(gray)

    rows = []
    used = None

    if method == "Baseline":

        quad = baseline_quad(
            hsv,
            small.shape
        )

        used = (
            "HSV tetap + kontur terbesar"
            if quad is not None else None
        )

    else:

        quad, rows = find_quad(
            edges,
            small.shape,
            cv2.RETR_LIST
        )

        used = (
            "Canny + kontur"
            if quad is not None else None
        )

        if quad is None:

            quad, rows = find_quad(
                otsu,
                small.shape,
                cv2.RETR_EXTERNAL
            )

            used = (
                "Otsu (cadangan)"
                if quad is not None else None
            )

        # Pakai kandidat kertas utuh bila jauh lebih besar
        # (Baseline tidak diubah agar tetap bisa jadi pembanding)
        paper = paper_quad(small) if method != "Baseline" else None

        if paper is not None and (
            quad is None
            or polygon_area(order_points(paper))
            > 1.15 * polygon_area(order_points(quad))
        ):
            quad = paper
            used = "Mask kertas (saturasi rendah)"

    corners = None

    if quad is not None:

        corners = order_points(
            quad / scale
        )

        corners[:, 0] = np.clip(
            corners[:, 0],
            0,
            W - 1
        )

        corners[:, 1] = np.clip(
            corners[:, 1],
            0,
            H - 1
        )

    return {
        "corners": corners,
        "used": used,
        "rows": rows,
        "small": small,
        "scale": scale,
        "stages": {
            "Grayscale": gray,
            "CLAHE": clahe,
            "Gaussian Blur": blurred,
            "Canny + Closing": edges,
            "Mask HSV (tetap)": hsv,
            "Mask Otsu": otsu
        }
    }


# ==========================================
# 4. PERSPECTIVE CORRECTION
# ==========================================

def validate_corners(points, shape):

    h, w = shape[:2]

    pts = np.asarray(
        points,
        dtype=np.float32
    )

    if pts.shape != (4, 2) or not np.all(np.isfinite(pts)):
        return False, "Koordinat sudut tidak valid."

    q = order_points(pts)

    if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
        return False, "Keempat sudut membentuk bidang cekung atau bersilangan."

    if polygon_area(q) < 0.02 * h * w:
        return False, "Area dokumen terlalu kecil."

    top, bottom, left, right = side_lengths(q)

    if min(top, bottom, left, right) < 20:
        return False, "Ada sisi dokumen yang terlalu pendek."

    return True, ""


def perspective_transform(
    image,
    points,
    max_side=MAX_OUTPUT_SIDE
):

    rect = order_points(points)

    top, bottom, left, right = side_lengths(rect)

    width = int(round(max(top, bottom)))
    height = int(round(max(left, right)))

    if width < 2 or height < 2:
        return np.array([])

    if max(width, height) > max_side:

        scale = max_side / max(width, height)

        width = max(2, round(width * scale))
        height = max(2, round(height * scale))

    destination = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype=np.float32)

    matrix = cv2.getPerspectiveTransform(
        rect,
        destination
    )

    return cv2.warpPerspective(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )


def trim_edges(image, pct=TRIM_PCT):

    h, w = image.shape[:2]

    dx = round(w * pct / 100)
    dy = round(h * pct / 100)

    if w - 2 * dx >= 50 and h - 2 * dy >= 50:

        return image[
            dy:h - dy,
            dx:w - dx
        ]

    return image


# ==========================================
# 5. ESTIMASI PENCAHAYAAN
# ==========================================

def estimate_background(channel):
    """
    Memperkirakan pencahayaan latar dokumen.

    Morphological closing membantu menghilangkan
    detail gelap seperti tulisan dari estimasi latar.

    Proses dilakukan pada resolusi kecil agar efisien.
    """

    h, w = channel.shape

    scale = min(
        1.0,
        600.0 / max(h, w)
    )

    if scale < 1:

        small = cv2.resize(
            channel,
            (
                round(w * scale),
                round(h * scale)
            ),
            interpolation=cv2.INTER_AREA
        )

    else:
        small = channel

    kernel_size = max(
        15,
        int(0.10 * min(small.shape))
    )

    kernel_size |= 1

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size)
    )

    background = cv2.morphologyEx(
        small,
        cv2.MORPH_CLOSE,
        kernel
    )

    background = cv2.GaussianBlur(
        background,
        (0, 0),
        kernel_size / 2.0
    )

    background = cv2.resize(
        background,
        (w, h),
        interpolation=cv2.INTER_LINEAR
    ).astype(np.float32)

    minimum = 0.5 * np.percentile(
        background,
        90
    )

    return np.maximum(
        background,
        minimum
    )


# ==========================================
# 6. ENHANCED COLOR
# ==========================================

def enhance_color(
    rgb,
    gamma=1.4,
    sharpness=0.8,
    stages=None
):
    """
    Enhancement berwarna.

    1. Normalisasi pencahayaan.
    2. Bilateral denoising.
    3. Gamma correction.
    4. Unsharp masking.

    Pemrosesan hanya dilakukan pada kanal L (Lab).
    """

    L, a, b = cv2.split(
        cv2.cvtColor(
            rgb,
            cv2.COLOR_RGB2LAB
        )
    )

    background = estimate_background(L)

    normalized = np.clip(
        L.astype(np.float32) / background * PAPER_TARGET,
        0,
        255
    ).astype(np.uint8)

    denoised = cv2.bilateralFilter(
        normalized,
        5,
        15,
        5
    )

    lut = (
        255.0 *
        (np.arange(256) / 255.0) ** gamma
    ).clip(0, 255).astype(np.uint8)

    contrast = cv2.LUT(
        denoised,
        lut
    )

    blurred = cv2.GaussianBlur(
        contrast,
        (0, 0),
        1.2
    )

    sharpened = cv2.addWeighted(
        contrast,
        1 + sharpness,
        blurred,
        -sharpness,
        0
    )

    if stages is not None:

        stages.update({
            "Kanal L (Lab)": L,
            "Estimasi latar": np.clip(background, 0, 255).astype(np.uint8),
            "Normalisasi pencahayaan": normalized,
            "Denoise bilateral": denoised,
            "Gamma correction": contrast,
            "Unsharp mask": sharpened
        })

    return cv2.cvtColor(
        cv2.merge([sharpened, a, b]),
        cv2.COLOR_LAB2RGB
    )


# ==========================================
# 7. BLACK & WHITE ENHANCEMENT
# ==========================================

def enhance_black_white(
    image,
    gamma=BW_GAMMA,
    sharpness=BW_SHARPNESS,
    stages=None
):
    """
    Enhancement monokrom bergaya hasil scanner.

    1. Grayscale + non-local means denoising
    2. Perbesaran (Lanczos) bila resolusi kecil
    3. Normalisasi terhadap latar kertas + unsharp masking
    4. Peregangan level adaptif lokal (tinta tipis ikut digelapkan)
    5. Pembersihan sisa bayangan di tepi
    """

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, None, BW_DENOISE, 7, 21)

    scale = max(1.0, BW_SIDE / max(gray.shape))
    big = cv2.resize(
        denoised, None, fx=scale, fy=scale,
        interpolation=cv2.INTER_CUBIC
    ).astype(np.float32)

    k = max(15, int(BW_BG_FRAC * min(big.shape))) | 1
    background = cv2.morphologyEx(
        big,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    )
    background = cv2.GaussianBlur(background, (0, 0), k / 2)

    normalized = big / np.maximum(background, 1.0)
    normalized += sharpness * (
        normalized - cv2.GaussianBlur(normalized, (0, 0), 1.8)
    )
    darkness = np.clip(1.0 - normalized, 0, 1)

    # Titik hitam mengikuti tinta terpekat di sekitar tiap piksel
    local_ink = cv2.GaussianBlur(
        cv2.dilate(darkness, np.ones((15, 15), np.uint8)), (0, 0), 12
    )
    high = np.maximum(local_ink * BW_LOCAL_INK, BW_MIN_INK)

    level = np.clip(
        (darkness - BW_NOISE_FLOOR) / (high - BW_NOISE_FLOOR), 0, 1
    ) ** gamma

    # Buang bintik: gumpalan kecil atau yang hanya abu-abu samar
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (level > 0.08).astype(np.uint8)
    )
    peak = np.zeros(count, np.float32)
    np.maximum.at(peak, labels.ravel(), level.ravel().astype(np.float32))
    speck = (
        (stats[:, cv2.CC_STAT_AREA] < BW_SPECK_AREA) | (peak < BW_SPECK_PEAK)
    )
    speck[0] = False
    level[speck[labels]] = 0

    result = (255.0 * (1.0 - level)).astype(np.uint8)

    # Hapus gumpalan gelap yang menempel di tepi (sisa meja/bayangan)
    h, w = result.shape
    margin = round(0.02 * min(h, w))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (result < 200).astype(np.uint8)
    )

    for i in range(1, count):

        x, y, bw, bh = stats[i, :4]

        # Harus menyentuh tepi DAN seluruhnya berada di pinggiran
        if ((y == 0 and bh <= margin) or (y + bh == h and bh <= margin)
                or (x == 0 and bw <= margin) or (x + bw == w and bw <= margin)):
            result[labels == i] = 255

    # Garis tipis sisa tepi kertas
    e = max(2, round(0.005 * min(h, w)))
    result[:e], result[-e:], result[:, :e], result[:, -e:] = 255, 255, 255, 255

    if stages is not None:

        stages.update({
            "1. Grayscale": gray,
            "2. Denoising": denoised,
            "3. Estimasi latar": np.clip(background, 0, 255).astype(np.uint8),
            "4. Normalisasi + sharpening": (
                255 * np.clip(normalized, 0, 1)
            ).astype(np.uint8),
            "5. Level adaptif": result
        })

    return cv2.cvtColor(result, cv2.COLOR_GRAY2RGB)


# ==========================================
# 8. FUNGSI UTAMA ENHANCEMENT
# ==========================================

def enhance_document(
    image,
    mode,
    gamma=1.4,
    sharpness=0.8,
    stages=None
):
    """
    Mengatur pilihan hasil scan.

    Original      : tanpa enhancement.
    Enhanced      : enhancement berwarna.
    Black & White : enhancement monokrom.
    """

    if mode == "Original":
        return image.copy()

    if mode == "Enhanced":

        return enhance_color(
            image,
            gamma,
            sharpness,
            stages
        )

    if mode == "Black & White":

        return enhance_black_white(
            image,
            stages=stages
        )

    raise ValueError(
        f"Mode tidak dikenal: {mode}"
    )


# ==========================================
# 9. EKSPOR
# ==========================================

def encode_image(rgb, mode, fmt):

    pil = Image.fromarray(rgb)

    buffer = io.BytesIO()

    if fmt == "PNG":

        pil.save(
            buffer,
            "PNG"
        )

        return buffer.getvalue(), "image/png", "png"

    if fmt == "JPG":

        pil.save(
            buffer,
            "JPEG",
            quality=95,
            subsampling=0
        )

        return buffer.getvalue(), "image/jpeg", "jpg"

    if fmt == "PDF":

        dpi = max(
            72.0,
            max(pil.size) / 11.69
        )

        pdf_image = (
            pil.convert("L")
            if mode == "Black & White"
            else pil
        )

        pdf_image.save(
            buffer,
            "PDF",
            resolution=dpi,
            quality=95
        )

        return buffer.getvalue(), "application/pdf", "pdf"

    raise ValueError(
        f"Format ekspor tidak dikenal: {fmt}"
    )


# ==========================================
# 10. VISUALISASI
# ==========================================

def draw_corners(
    image,
    corners,
    color=(0, 255, 0),
    max_side=1200,
    tags=True
):

    display = fit_display(
        image,
        max_side
    )

    scale = display.shape[1] / image.shape[1]

    output = display.copy()

    thickness = max(
        2,
        round(max(output.shape[:2]) / 350)
    )

    points = (
        order_points(corners) * scale
    ).astype(np.int32)

    cv2.polylines(
        output,
        [points.reshape(-1, 1, 2)],
        True,
        color,
        thickness,
        cv2.LINE_AA
    )

    for i, (x, y) in enumerate(points):

        cv2.circle(
            output,
            (int(x), int(y)),
            thickness * 3,
            (255, 60, 60),
            -1,
            cv2.LINE_AA
        )

        if tags:

            cv2.putText(
                output,
                CORNER_TAGS[i],
                (int(x) + thickness * 4, int(y) - thickness * 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35 + 0.12 * thickness,
                (255, 230, 0),
                max(1, thickness // 2 + 1),
                cv2.LINE_AA
            )

    return output


def visualize_contours(image, binary):
    """Menampilkan 10 kontur terbesar."""

    contours = cv2.findContours(
        binary.copy(),
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )[-2]

    output = image.copy()

    contours = sorted(
        contours,
        key=cv2.contourArea,
        reverse=True
    )[:10]

    for i, contour in enumerate(contours):

        color = (
            int(50 + i * 20),
            255 - i * 20,
            50 + i * 10
        )

        cv2.drawContours(
            output,
            [contour],
            -1,
            color,
            2
        )

        x, y, _, _ = cv2.boundingRect(
            contour
        )

        cv2.putText(
            output,
            str(i + 1),
            (x, y + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    return output
