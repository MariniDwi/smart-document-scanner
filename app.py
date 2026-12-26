"""
app.py - antarmuka Streamlit Smart Document Scanner.

Dua tampilan (toggle "Mode PCD"):
  - Pengguna : upload -> tarik titik sudut -> pilih mode -> unduh.
  - PCD      : tahapan pengolahan citra + pilihan metode deteksi + simpan ground truth.
"""

import base64
import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

import scanner as sc

GT_FILE = Path(__file__).parent / "eval" / "ground_truth.csv"
EDITOR_DIR = Path(__file__).parent / "_corner_editor"

# ==========================================
# 1. KOMPONEN TARIK-SUDUT (HTML/JS tertanam, hanya urusan antarmuka)
# ==========================================

EDITOR_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
  html, body { margin: 0; padding: 0; background: transparent; }
  canvas { display: block; touch-action: none; border-radius: 8px; cursor: grab; }
</style></head>
<body><canvas id="c"></canvas>
<script>
  const post = (type, extra) =>
    window.parent.postMessage(Object.assign({ isStreamlitMessage: true, type: type }, extra), "*");
  const cv = document.getElementById("c"), ctx = cv.getContext("2d");
  const R = 11, HIT = 30;
  let img = new Image(), imgSrc = null, pts = null, token = null;
  let maxW = 480, W = 0, H = 0, drag = -1;

  function layout() {
    if (!img.naturalWidth) return;
    W = Math.round(Math.min(window.innerWidth || maxW, maxW));
    H = Math.round(W * img.naturalHeight / img.naturalWidth);
    cv.width = W; cv.height = H;
    post("streamlit:setFrameHeight", { height: H + 6 });
  }

  function draw() {
    if (!pts || !img.naturalWidth) return;
    ctx.clearRect(0, 0, W, H);
    ctx.drawImage(img, 0, 0, W, H);
    ctx.beginPath();
    pts.forEach((p, i) => (i ? ctx.lineTo(p[0] * W, p[1] * H) : ctx.moveTo(p[0] * W, p[1] * H)));
    ctx.closePath();
    ctx.fillStyle = "rgba(34,197,94,0.15)"; ctx.fill();
    ctx.lineWidth = 3; ctx.strokeStyle = "#22c55e"; ctx.stroke();
    pts.forEach((p, i) => {
      ctx.beginPath(); ctx.arc(p[0] * W, p[1] * H, R, 0, 6.2832);
      ctx.fillStyle = i === drag ? "#f59e0b" : "#ffffff"; ctx.fill();
      ctx.lineWidth = 3; ctx.strokeStyle = "#16a34a"; ctx.stroke();
    });
  }

  function pos(e) {
    const r = cv.getBoundingClientRect();
    return [(e.clientX - r.left) * (W / r.width), (e.clientY - r.top) * (H / r.height)];
  }

  cv.addEventListener("pointerdown", (e) => {
    if (!pts) return;
    const [x, y] = pos(e);
    let best = -1, bd = HIT;
    pts.forEach((p, i) => {
      const d = Math.hypot(p[0] * W - x, p[1] * H - y);
      if (d < bd) { bd = d; best = i; }
    });
    if (best >= 0) { drag = best; cv.setPointerCapture(e.pointerId); cv.style.cursor = "grabbing"; draw(); }
  });
  cv.addEventListener("pointermove", (e) => {
    if (drag < 0) return;
    const [x, y] = pos(e);
    pts[drag] = [Math.min(1, Math.max(0, x / W)), Math.min(1, Math.max(0, y / H))];
    draw();
  });
  const release = () => {
    if (drag < 0) return;
    drag = -1; cv.style.cursor = "grab"; draw();
    post("streamlit:setComponentValue", { value: pts.map((p) => [p[0], p[1]]), dataType: "json" });
  };
  cv.addEventListener("pointerup", release);
  cv.addEventListener("pointercancel", release);

  window.addEventListener("message", (ev) => {
    if (!ev.data || ev.data.type !== "streamlit:render") return;
    const a = ev.data.args;
    maxW = a.max_width;
    if (a.token !== token) { token = a.token; pts = a.corners.map((p) => [p[0], p[1]]); }
    if (a.image !== imgSrc) {
      imgSrc = a.image; img = new Image();
      img.onload = () => { layout(); draw(); };
      img.src = a.image;
    } else { layout(); draw(); }
  });
  post("streamlit:componentReady", { apiVersion: 1 });
</script></body></html>
"""


@st.cache_resource
def get_corner_editor():
    EDITOR_DIR.mkdir(exist_ok=True)
    page = EDITOR_DIR / "index.html"
    if not page.exists() or page.read_text(encoding="utf-8") != EDITOR_HTML:
        page.write_text(EDITOR_HTML, encoding="utf-8")
    return components.declare_component("corner_editor", path=str(EDITOR_DIR))


# ==========================================
# 2. CACHE (agar slider/radio tidak memproses ulang)
# ==========================================

@st.cache_data(show_spinner=False, max_entries=4)
def cached_load(file_bytes):
    return sc.load_image(file_bytes)


@st.cache_data(show_spinner=False, max_entries=8)
def cached_detect(image, method):
    return sc.detect_document(image, method)


@st.cache_data(show_spinner=False, max_entries=8)
def cached_process(image, mode, gamma, sharpness):
    return sc.enhance_document(image, mode, gamma, sharpness)


@st.cache_data(show_spinner=False, max_entries=4)
def cached_encode(rgb, mode, fmt):
    return sc.encode_image(rgb, mode, fmt)


@st.cache_data(show_spinner=False, max_entries=4)
def preview_url(image):
    small = sc.fit_display(image, 800)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def show_image(img, caption=None):
    """Gambar selalu selebar kolomnya (batas ukuran diatur CSS), jadi tidak meluber di HP."""
    try:
        st.image(img, caption=caption, width="stretch")
    except Exception:  # Streamlit versi lama
        st.image(img, caption=caption, use_container_width=True)


def save_ground_truth(name, corners, shape):
    """Menyimpan sudut (ternormalisasi 0..1) ke eval/ground_truth.csv untuk evaluate.py."""
    h, w = shape[:2]
    norm = (corners / np.array([w - 1, h - 1], np.float32)).flatten()
    rows = {}
    if GT_FILE.exists():
        with open(GT_FILE, newline="", encoding="utf-8") as f:
            rows = {r[0]: r for r in list(csv.reader(f))[1:]}
    rows[name] = [name] + [f"{v:.5f}" for v in norm]
    GT_FILE.parent.mkdir(exist_ok=True)
    with open(GT_FILE, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["filename", "x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4"])
        wr.writerows(rows.values())
    return len(rows)


# ==========================================
# 2b. TEMA VISUAL (pixel art, hitam + lime + pink)
# ==========================================

SPRITES = {
    "sprout": ([
        "............",
        "...kk..kk...",
        "..kllk.kggk.",
        ".klllkkgggk.",
        ".kllllkggk..",
        "..kkkkkkk...",
        ".....kg.....",
        ".....kg.....",
        "..kkkkkkkk..",
        "..kppppppk..",
        "...kppppk...",
        "...kpddpk...",
        "....kkkk....",
    ], {"k": "#111111", "l": "#9be36d", "g": "#3fa34d", "p": "#f4727f", "d": "#c9404f"}),
    "heart": ([
        ".kkk.kkk.",
        "kpppkpppk",
        "kpwppppdk",
        "kppppppdk",
        ".kppppdk.",
        "..kppdk..",
        "...kdk...",
        "....k....",
    ], {"k": "#111111", "p": "#f8a3b1", "w": "#ffffff", "d": "#e8808f"}),
    "doc": ([
        "kkkkkkkkk",
        "kwwwwwwwk",
        "kwggggwwk",
        "kwwwwwwwk",
        "kwggggggk",
        "kwwwwwwwk",
        "kwggggwwk",
        "kwwwwwwwk",
        "kwggggggk",
        "kwwwwwwwk",
        "kkkkkkkkk",
    ], {"k": "#111111", "w": "#ffffff", "g": "#86a85f"}),
}


def pixel_svg(name, px=5):
    """Ikon pixel art sebagai SVG (tiap sel = satu kotak)."""
    grid, palette = SPRITES[name]
    rects = "".join(
        f'<rect x="{x * px}" y="{y * px}" width="{px}" height="{px}" fill="{palette[c]}"/>'
        for y, row in enumerate(grid) for x, c in enumerate(row) if c in palette
    )
    return (f'<svg width="{len(grid[0]) * px}" height="{len(grid) * px}" '
            f'shape-rendering="crispEdges" xmlns="http://www.w3.org/2000/svg">{rects}</svg>')


def section(title, icon=None):
    ico = f'<span class="sec-ico">{pixel_svg(icon, 3)}</span>' if icon else ""
    return f'<div class="sec">{ico}<span>{title}</span></div>'


STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;600;700&family=Pixelify+Sans:wght@500;700&display=swap');

:root { --lime:#dcf9a0; --lime-2:#c9f27a; --green:#86a85f; --pink:#fbd3d6; --ink:#0b0b0b; }

/* latar utama krem lembut + kotak pixel kecil sebagai dekorasi */
:root { --cream:#fbf5e6; }
.stApp {
  background-color:var(--cream);
  background-image:linear-gradient(#c9f27a,#c9f27a),linear-gradient(#f8a3b1,#f8a3b1),linear-gradient(#9be36d,#9be36d),
                   linear-gradient(#c9f27a,#c9f27a),linear-gradient(#f8a3b1,#f8a3b1),linear-gradient(#9be36d,#9be36d);
  background-size:12px 12px; background-repeat:no-repeat; background-attachment:fixed;
  background-position:3% 16%, 97% 24%, 2% 58%, 98% 70%, 6% 94%, 94% 92%;
}
header[data-testid="stHeader"] { background:transparent; }
.block-container { max-width:1180px; padding-top:2rem; padding-bottom:3rem; }

/* font */
.stApp p, .stApp label, .stApp li, .stApp button, .stApp input, .stApp textarea,
.stApp [data-testid="stCaptionContainer"], .stApp [data-baseweb="tab"] {
  font-family:'Montserrat', sans-serif;
}
.pix, .hero-title { font-family:'Pixelify Sans','Courier New',monospace; }

/* kartu */
.st-key-hero, .st-key-upload, .st-key-card_left, .st-key-card_right, .st-key-pcd {
  position:relative; border-radius:36px; padding:1.5rem 1.8rem; color:var(--ink); overflow:hidden;
  border:2px solid var(--ink); box-shadow:6px 6px 0 var(--ink);
}
.st-key-hero { background:linear-gradient(180deg,#ffffff 0%,#eefcc8 45%,var(--lime-2) 100%); }
.st-key-upload { background:var(--pink); }
.st-key-card_left, .st-key-pcd { background:linear-gradient(180deg,#ffffff 0%,#f4fdd9 100%); }
.st-key-card_right { background:var(--lime); }
.st-key-hero::before {            /* konfeti pixel */
  content:""; position:absolute; width:9px; height:9px; background:#9be36d; top:22px; left:46%;
  box-shadow:70px 34px 0 #c9f27a, 150px -6px 0 #f8a3b1, 260px 40px 0 #9be36d, 340px 8px 0 #c9f27a,
             -120px 60px 0 #c9f27a, 420px 70px 0 #f8a3b1, 520px 20px 0 #9be36d, -230px 18px 0 #f8a3b1;
}

/* judul */
.hero-wrap { display:flex; align-items:center; gap:1.1rem; }
.hero-title { font-weight:700; font-size:2.5rem; line-height:1.02; letter-spacing:.04em; color:#000; }
.hero-title span { color:var(--green); }
.hero-sub { margin-top:.5rem; font-size:.85rem; color:#3b4a2a; }
.sec { display:flex; align-items:center; gap:.6rem; margin-bottom:.8rem; }
.sec span:last-child { font-family:'Pixelify Sans','Courier New',monospace; font-weight:700; font-size:1.35rem; letter-spacing:.04em; }
.sec-ico { display:inline-flex; }

/* tombol pill */
button[data-testid^="stBaseButton"] {
  background:#000; color:#fff; border:none; border-radius:999px; padding:.45rem 1.4rem; font-weight:700;
}
button[data-testid^="stBaseButton"] p { color:#fff; font-weight:700; }
button[data-testid^="stBaseButton"]:hover { background:#2a3a14; }
.stDownloadButton button[data-testid^="stBaseButton"] { background:var(--green); }
.stDownloadButton button[data-testid^="stBaseButton"]:hover { background:#6f8f4b; }

/* pilihan mode & format sebagai chip */
div[role="radiogroup"] { gap:.4rem; }
label[data-baseweb="radio"] {
  background:#fff; border:2px solid #111; border-radius:999px; padding:.2rem 1rem; margin:0;
}
label[data-baseweb="radio"] > div:first-child { display:none; }
label[data-baseweb="radio"] p { font-weight:700; font-size:.85rem; }
label[data-baseweb="radio"]:has(input:checked) { background:#000; }
label[data-baseweb="radio"]:has(input:checked) p { color:#fff; }

/* input */
[data-testid="stFileUploaderDropzone"] { background:#fff; border:3px dashed #111; border-radius:24px; }
[data-testid="stFileUploaderDropzone"] button { background:#000; color:#fff; border-radius:999px; border:none; }
div[data-baseweb="select"] > div { border-radius:999px; border:2px solid #111; background:#fff; }

/* gambar & tab */
.stApp img { border-radius:18px; }
button[data-baseweb="tab"] { font-weight:700; }
.st-key-card_right [data-testid="stCaptionContainer"] { color:#3b4a2a; }

/* gambar tidak pernah melebihi kolom; hasil scan dibatasi 420px di layar lebar */
html, body, .stApp { overflow-x:hidden; }
[data-testid="stImage"] { max-width:100%; }
[data-testid="stImage"] img { max-width:100%; height:auto; }
.st-key-card_right [data-testid="stImage"] { max-width:420px; }
.hero-wrap { flex-wrap:wrap; }

@media (max-width:640px) {
  .block-container { padding-left:.8rem; padding-right:.8rem; }
  .st-key-hero, .st-key-upload, .st-key-card_left, .st-key-card_right, .st-key-pcd {
    padding:1rem; border-radius:24px; box-shadow:4px 4px 0 var(--ink);
  }
  .hero-title { font-size:1.6rem; }
  .sec span:last-child { font-size:1.1rem; }
}
</style>
"""


# ==========================================
# 3. TAMPILAN
# ==========================================

def _bump(key):
    st.session_state[key] = st.session_state.get(key, 0) + 1


def corner_editor(image, det, token_base, pcd):
    """Gambar dengan titik sudut yang bisa ditarik. Mengembalikan sudut terurut atau None."""
    h, w = image.shape[:2]
    start = det["corners"]
    if start is None:
        mx, my = 0.05 * w, 0.05 * h
        start = np.array([[mx, my], [w - 1 - mx, my], [w - 1 - mx, h - 1 - my], [mx, h - 1 - my]], np.float32)
        st.warning("Dokumen belum terdeteksi. Tarik titik putih ke keempat sudut dokumen.")
    else:
        st.caption("Tarik titik putih jika sudut kurang pas.")
    if pcd and det["used"]:
        st.caption(f"Sudut awal dari: {det['used']}")

    reset_key = f"{token_base}_reset"
    token = f"{token_base}_{st.session_state.get(reset_key, 0)}"
    scale = np.array([w - 1, h - 1], np.float32)
    value = get_corner_editor()(
        image=preview_url(image), corners=(sc.order_points(start) / scale).tolist(),
        token=token, max_width=480, key=f"editor_{token}", default=None,
    )
    st.button("Reset sudut", on_click=_bump, args=(reset_key,))

    pts = start if value is None else np.array(value, np.float32) * scale
    ok, msg = sc.validate_corners(pts, image.shape)
    if not ok:
        st.error(msg)
        return None
    return sc.order_points(pts)


def result_view(warped, key, gamma=1.4, sharpness=0.8):
    """Pilih mode, lihat hasil, unduh."""
    mode = st.radio("Mode", sc.MODES, horizontal=True, key=f"{key}_mode")
    result = cached_process(warped, mode, gamma, sharpness)
    show_image(sc.fit_display(result, 1000), f"{mode} - {result.shape[1]} x {result.shape[0]} px")

    fmt = st.radio("Format unduhan", ["JPG", "PNG", "PDF"], horizontal=True, key=f"{key}_fmt")
    data, mime, ext = cached_encode(result, mode, fmt)
    st.download_button(f"Unduh {fmt} ({len(data) / 1024:.0f} KB)", data=data, mime=mime,
                       file_name=f"scan_{mode.lower().replace(' & ', '_').replace(' ', '_')}.{ext}")


def pcd_view(image, det, corners, warped, key, filename):
    """Tahapan pengolahan citra untuk keperluan tugas PCD."""
    st_ = det["stages"]
    t1, t2, t3, t4, t5 = st.tabs(
        ["1. Preprocessing", "2. Deteksi dokumen", "3. Perspective", "4. Enhancement", "5. Hasil & unduh"])

    with t1:
        st.write("Deteksi dijalankan pada gambar yang diperkecil (sisi terpanjang 1000 px).")
        names = ["Grayscale", "CLAHE", "Gaussian Blur", "Canny + Closing"]
        for col, (cap, img) in zip(st.columns(5), [("Citra asli", det["small"])] + [(n, st_[n]) for n in names]):
            with col:
                show_image(img, cap)

    with t2:
        st.write(f"Metode: **{det['used'] or 'tidak ada yang berhasil'}**. "
                 "Kontur diperiksa dari yang terbesar; yang pertama lolos validasi dipakai. "
                 "Pada metode Usulan, mask kertas (saturasi rendah) mengambil alih jika areanya "
                 "jauh lebih besar; tabel di bawah hanya berisi kandidat Canny/Otsu.")
        c1, c2, c3 = st.columns(3)
        with c1:
            show_image(sc.visualize_contours(det["small"], st_["Canny + Closing"]), "10 kontur terbesar (Canny)")
        with c2:
            show_image(st_["Mask HSV (tetap)"], "Mask HSV (tetap) - dipakai Baseline")
        with c3:
            show_image(st_["Mask Otsu"], "Mask Otsu - cadangan Usulan")
        if det["rows"]:
            st.dataframe(det["rows"], hide_index=True)

    with t3:
        c1, c2 = st.columns(2)
        with c1:
            show_image(sc.draw_corners(image, corners), "Empat sudut (TL, TR, BR, BL)")
            st.dataframe([{"sudut": t, "x": round(float(x), 1), "y": round(float(y), 1)}
                          for t, (x, y) in zip(sc.CORNER_TAGS, corners)], hide_index=True)
            if st.button("Simpan sudut ini sebagai ground truth",
                         help="Koreksi sudut secara manual dulu. Dipakai evaluate.py sebagai acuan."):
                n = save_ground_truth(filename, corners, image.shape)
                st.success(f"Tersimpan di eval/ground_truth.csv ({n} gambar).")
        with c2:
            show_image(sc.fit_display(warped, 1000),
                       f"getPerspectiveTransform + warpPerspective ({warped.shape[1]} x {warped.shape[0]} px)")

    with t4:
        kind = st.radio("Jalur enhancement", ["Enhanced", "Black & White"],
                        horizontal=True, key=f"{key}_stage_kind")
        c1, c2 = st.columns(2)
        gamma = c1.slider("Gamma (Enhanced)", 1.0, 2.0, 1.4, 0.1)
        sharpness = c2.slider("Ketajaman (Enhanced)", 0.0, 2.0, 0.8, 0.1)
        stages = {}
        sc.enhance_document(warped, kind, gamma, sharpness, stages)
        items = [("Hasil perspective (asli)", warped)] + list(stages.items())
        for i in range(0, len(items), 4):
            for col, (cap, img) in zip(st.columns(4), items[i:i + 4]):
                with col:
                    show_image(sc.fit_display(img, 600), cap)

    with t5:
        result_view(warped, f"{key}_pcd", gamma, sharpness)


def main():
    st.set_page_config(page_title="Smart Document Scanner", page_icon="📄", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)

    with st.container(key="hero"):
        c_title, c_meth, c_tog = st.columns([4, 1.3, 1.1], vertical_alignment="center")
        c_title.markdown(
            f'<div class="hero-wrap">{pixel_svg("sprout", 6)}<div>'
            '<div class="hero-title">SMART DOCUMENT<br><span>SCANNER</span></div>'
            '<div class="hero-sub">Foto dokumen jadi hasil scan yang lurus, bersih, dan tajam.</div>'
            '</div></div>', unsafe_allow_html=True)
        pcd = c_tog.toggle("Mode PCD", help="Tampilkan tahapan pengolahan citra untuk tugas PCD.")
        method = c_meth.selectbox("Metode deteksi", sc.METHODS) if pcd else "Usulan"

    upload_box = st.container(key="upload")
    with upload_box:
        st.markdown(section("1 · Unggah foto dokumen", "doc"), unsafe_allow_html=True)
        uploaded = st.file_uploader("Pilih foto dokumen", type=["jpg", "jpeg", "png"],
                                    label_visibility="collapsed")
        if uploaded is None:
            st.caption("Format JPG atau PNG. Foto diambil dari atas dengan seluruh dokumen terlihat.")
            return

    file_bytes = uploaded.getvalue()
    image, err = cached_load(file_bytes)
    if err:
        with upload_box:
            st.error(err)
        return
    image_id = hashlib.sha1(file_bytes).hexdigest()[:12]

    det = cached_detect(image, method)

    left, right = st.columns(2)
    with left, st.container(key="card_left"):
        st.markdown(section("2 · Atur sudut", "sprout"), unsafe_allow_html=True)
        corners = corner_editor(image, det, f"{image_id}_{method}", pcd)
    if corners is None:
        return

    warped = sc.perspective_transform(image, corners)
    if warped.size == 0:
        st.error("Ukuran hasil transformasi tidak valid.")
        return
    warped = sc.trim_edges(warped)

    with right, st.container(key="card_right"):
        st.markdown(section("3 · Hasil scan", "heart"), unsafe_allow_html=True)
        if not pcd:
            result_view(warped, image_id)
        else:
            show_image(sc.fit_display(warped, 1000), "Hasil perspective correction")

    if pcd:
        with st.container(key="pcd"):
            st.markdown(section("Tahapan pengolahan citra", "doc"), unsafe_allow_html=True)
            pcd_view(image, det, corners, warped, image_id, uploaded.name)


if __name__ == "__main__":
    main()
