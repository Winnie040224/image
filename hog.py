import os
import sqlite3
import numpy as np
import cv2
from pyzbar.pyzbar import decode, ZBarSymbol
import streamlit as st
import face_recognition

# ================== CONFIG ==================
DB_PATH = "students.db"
PHOTO_DIR = "photos"
os.makedirs(PHOTO_DIR, exist_ok=True)

# ================== Database ==================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id   TEXT PRIMARY KEY,
            name TEXT
        )
    """)
    conn.commit()
    conn.close()

def student_exists(student_id: str) -> bool:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT 1 FROM students WHERE id=? LIMIT 1", (student_id,))
    exists = cur.fetchone() is not None
    conn.close()
    return exists

def list_students():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT id, name FROM students ORDER BY name COLLATE NOCASE")
    rows = cur.fetchall()
    conn.close()
    return rows

def get_student_name(student_id: str):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT name FROM students WHERE id=?", (student_id,))
    row = cur.fetchone()
    conn.close()
    return row[0] if row else None

def register_student_to_db(sid, name):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("INSERT INTO students (id, name) VALUES (?, ?)", (sid, name))
    conn.commit()
    conn.close()

def delete_student(student_id: str):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("DELETE FROM students WHERE id=?", (student_id,))
    conn.commit()
    conn.close()

# ================== Barcode ==================
BARCODE_SYMBOLS = [
    ZBarSymbol.CODE128, ZBarSymbol.CODE39, ZBarSymbol.EAN13,
    ZBarSymbol.EAN8, ZBarSymbol.UPCA, ZBarSymbol.UPCE
]
def decode_barcode(frame):
    codes = decode(frame, symbols=BARCODE_SYMBOLS)
    if codes:
        try:
            return codes[0].data.decode("utf-8")
        except Exception:
            return str(codes[0].data)
    return None

# ================== Image helpers ==================
def bgr_from_st_image(uploaded_file):
    file_bytes = np.asarray(bytearray(uploaded_file.getvalue()), dtype=np.uint8)
    frame = cv2.imdecode(file_bytes, 1)  # BGR
    return frame

def rgb_from_bgr(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

def bgr_from_rgb(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

def draw_dashed_rect(img, pt1, pt2, color=(0,255,0), thickness=2, dash_len=8, gap_len=6):
    x1, y1 = pt1; x2, y2 = pt2
    for x in range(x1, x2, dash_len + gap_len):
        cv2.line(img, (x, y1), (min(x + dash_len, x2), y1), color, thickness)
        cv2.line(img, (x, y2), (min(x + dash_len, x2), y2), color, thickness)
    for y in range(y1, y2, dash_len + gap_len):
        cv2.line(img, (x1, y), (x1, min(y + dash_len, y2)), color, thickness)
        cv2.line(img, (x2, y), (x2, min(y + dash_len, y2)), color, thickness)

def draw_face_box_rgb(img, loc, color=(0,255,0), label=None):
    top, right, bottom, left = loc
    cv2.rectangle(img, (left, top), (right, bottom), color, 2)
    if label:
        y = max(0, top - 8)
        cv2.putText(img, label, (left, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

def portrait_roi_center(h, w, aspect_w=3, aspect_h=4, height_ratio=0.80):
    roi_h = int(h * height_ratio)
    roi_w = int(roi_h * aspect_w / aspect_h)
    max_w = int(w * 0.90)
    if roi_w > max_w:
        roi_w = max_w
        roi_h = int(roi_w * aspect_h / aspect_w)
    x1 = (w - roi_w) // 2
    y1 = (h - roi_h) // 2
    x2 = x1 + roi_w
    y2 = y1 + roi_h
    return x1, y1, x2, y2

def face_center_in_roi(loc, x1, y1, x2, y2):
    top, right, bottom, left = loc
    cx = (left + right) // 2; cy = (top + bottom) // 2
    return (x1 <= cx <= x2) and (y1 <= cy <= y2)

def side_by_side_canvas(id_rgb, id_loc, live_rgb, live_loc, distance, threshold):
    """Draw everything in BGR, return RGB to display (avoid blue tint)."""
    is_match = distance <= (1 - threshold)

    # Convert inputs (currently RGB) to BGR for drawing
    id_bgr   = bgr_from_rgb(id_rgb)
    live_bgr = bgr_from_rgb(live_rgb)

    id_disp   = id_bgr.copy()
    live_disp = live_bgr.copy()
    if id_loc:   # face_recognition loc uses (top, right, bottom, left)
        top, right, bottom, left = id_loc[0]
        cv2.rectangle(id_disp, (left, top), (right, bottom), (0,255,0), 2)
        cv2.putText(id_disp, "ID", (left, max(0, top-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2, cv2.LINE_AA)
    if live_loc:
        top, right, bottom, left = live_loc[0]
        cv2.rectangle(live_disp, (left, top), (right, bottom), (0,255,0), 2)
        cv2.putText(live_disp, "Live", (left, max(0, top-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2, cv2.LINE_AA)

    target_h = 320
    def resize_keep(img):
        h0, w0 = img.shape[:2]
        s = target_h / float(h0)
        return cv2.resize(img, (int(w0*s), target_h), interpolation=cv2.INTER_AREA)

    id_disp   = resize_keep(id_disp)
    live_disp = resize_keep(live_disp)

    gap = 16
    H = target_h + 64
    W = id_disp.shape[1] + gap + live_disp.shape[1]
    canvas = np.full((H, W, 3), 255, np.uint8)
    canvas[52:52+target_h, 0:id_disp.shape[1]] = id_disp
    canvas[52:52+target_h, id_disp.shape[1]+gap: id_disp.shape[1]+gap+live_disp.shape[1]] = live_disp

    title = f"{'MATCH' if is_match else 'NO MATCH'}   distance={distance:.4f}   similarity~{(1-distance)*100:.1f}%   threshold={threshold:.2f}"
    cv2.putText(canvas, title, (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 2, cv2.LINE_AA)

    # Convert back to RGB for Streamlit
    return rgb_from_bgr(canvas)

def placeholder_with_dashed_box(width=640, height=400, aspect_w=3, aspect_h=4, height_ratio=0.80):
    img = np.zeros((height, width, 3), np.uint8); img[:] = (32,32,32)  # BGR
    x1, y1, x2, y2 = portrait_roi_center(height, width, aspect_w, aspect_h, height_ratio)
    draw_dashed_rect(img, (x1, y1), (x2, y2), (0,255,0), 2, 10, 6)
    cv2.putText(img, "Align ID vertically inside the dashed box",
                (20, max(28, y1-12)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)
    return rgb_from_bgr(img)  # use cvtColor instead of [:, :, ::-1]

# ================== Streamlit App ==================
st.set_page_config(page_title="Student System", layout="centered")

st.markdown("""
<style>
hr { margin: 10px 0 !important; border: 0; border-top: 1px solid rgba(255,255,255,0.15); }
div.stButton > button { white-space: nowrap; min-width: 140px; padding: .6rem 1.1rem; font-weight: 600; }
.name { font-size: 2.2rem; font-weight: 900; margin: 0 0 10px 0; letter-spacing:.3px; }
.right-align { display: flex; justify-content: flex-end; }
.slim { margin-top: 8px; margin-bottom: 8px; }
</style>
""", unsafe_allow_html=True)

st.title("🎓 Student Registration System")
init_db()

ss = st.session_state

# ===== Utility: reset all verify states =====
def reset_verify():
    keys = [
        "verify_step","verify_sid","verify_name","verify_id_rgb","verify_id_crop_rgb",
        "verify_live_rgb","verify_distance","verify_match","verify_canvas_rgb"
    ]
    for k in keys:
        ss.pop(k, None)
    ss["verify_threshold"] = 0.50
    ss["verify_step"] = 1

# ===== Init session state =====
ss.setdefault("sid", None)
ss.setdefault("registered_student", None)
ss.setdefault("verify_step", 1)
ss.setdefault("verify_sid", None)
ss.setdefault("verify_name", None)
ss.setdefault("verify_id_rgb", None)
ss.setdefault("verify_id_crop_rgb", None)
ss.setdefault("verify_live_rgb", None)
ss.setdefault("verify_distance", None)
ss.setdefault("verify_threshold", 0.50)
ss.setdefault("verify_match", None)
ss.setdefault("verify_canvas_rgb", None)

tab_reg, tab_verify, tab_list = st.tabs(["Register", "Convo Verify", "List Students"])

# ---------------------- Register Tab ----------------------
with tab_reg:
    st.subheader("Register Student")

    if ss.get("registered_student"):
        student = ss["registered_student"]
        st.success(
            f"🎉 Registered Student:\n\n"
            f"**Name:** {student['name']}\n\n"
            f"**Barcode:** {student['sid']}"
        )
        if st.button("🔄 Register Another Student"):
            ss["registered_student"] = None
            ss.pop("sid", None)
            st.rerun()
    else:
        barcode_photo = st.camera_input("📷 Capture Barcode")
        if barcode_photo is not None:
            frame = bgr_from_st_image(barcode_photo)
            st.image(rgb_from_bgr(frame), caption="Captured Frame", use_container_width=True)
            sid = decode_barcode(frame)
            if sid:
                ss["sid"] = sid
                st.success(f"✅ Detected Barcode: {sid}")
            else:
                st.warning("No barcode detected, try again.")

        sid = ss.get("sid", None)
        if sid:
            if student_exists(sid):
                st.error(f"⛔ This barcode is already registered: {sid}")
            else:
                with st.form(key="register_form", clear_on_submit=False):
                    name = st.text_input("Enter Student Name")
                    submit = st.form_submit_button("Register Student")
                    if submit:
                        if not name.strip():
                            st.error("Name cannot be empty.")
                        else:
                            register_student_to_db(sid, name.strip())
                            ss["registered_student"] = {"sid": sid, "name": name.strip()}
                            ss.pop("sid", None)
                            st.rerun()

# ---------------------- Convo Verify Tab ----------------------
with tab_verify:
    if ss.get("verify_step", 1) != 4:
        st.subheader("Convo Verify")

    # ===== STEP 1 =====
    if ss["verify_step"] == 1:
        st.markdown("**Step 1 — Scan Student Barcode OR Enter Manually**")

        v_barcode_photo = st.camera_input("📷 Capture Barcode for Verification")
        if v_barcode_photo is not None:
            frame = bgr_from_st_image(v_barcode_photo)
            st.image(rgb_from_bgr(frame), caption="Barcode Frame", use_container_width=True)
            sid = decode_barcode(frame)
            if sid:
                name = get_student_name(sid)
                if name:
                    ss["verify_sid"] = sid
                    ss["verify_name"] = name
                    st.success(f"✅ Student found: **{name}** ({sid})")
                else:
                    st.error("❌ Barcode valid but student not found in DB.")
            else:
                st.warning("No barcode detected, try again.")

        st.markdown("— or —")
        man_sid = st.text_input("Manual barcode")
        if st.button("Load Student"):
            if man_sid.strip():
                name = get_student_name(man_sid.strip())
                if name:
                    ss["verify_sid"] = man_sid.strip()
                    ss["verify_name"] = name
                    st.success(f"✅ Student found: **{name}** ({man_sid.strip()})")
                else:
                    st.error("Student not found.")

        colA, colB = st.columns([1,1])
        with colA:
            if st.button("🔄 Reset"):
                reset_verify()
                st.rerun()
        with colB:
            next_enabled = bool(ss.get("verify_sid") and ss.get("verify_name"))
            if st.button("➡️ Next: Capture & Compare", disabled=not next_enabled):
                ss["verify_step"] = 2
                st.rerun()

    # ===== STEP 2 =====
    elif ss["verify_step"] == 2:
        st.markdown(f"**Student:** {ss.get('verify_name','?')}  \n**Barcode:** {ss.get('verify_sid','?')}")
        st.markdown("<hr>", unsafe_allow_html=True)

        st.markdown("**Step 2a — Capture ID Face (vertical dashed box)**")
        st.image(
            placeholder_with_dashed_box(width=720, height=420, aspect_w=3, aspect_h=4, height_ratio=0.80),
            caption="Align your student ID vertically inside the dashed box (reference)",
            use_container_width=True
        )

        id_photo = st.camera_input("📸 ID Face Photo")
        if id_photo is not None:
            bgr = bgr_from_st_image(id_photo)
            rgb = rgb_from_bgr(bgr)
            h, w = rgb.shape[:2]
            x1, y1, x2, y2 = portrait_roi_center(h, w, aspect_w=3, aspect_h=4, height_ratio=0.80)
            disp = rgb.copy()
            draw_dashed_rect(disp, (x1, y1), (x2, y2), (0,255,0), 2, 10, 6)

            locs = face_recognition.face_locations(rgb, number_of_times_to_upsample=1, model="hog")
            face_ok = False
            if len(locs) > 0:
                draw_face_box_rgb(disp, locs[0], (0,255,0), "ID")
                face_ok = face_center_in_roi(locs[0], x1, y1, x2, y2)

            st.image(disp, caption=("ID face OK (center in vertical box)" if face_ok else "Face not centered in ROI"),
                     use_container_width=True)

            if face_ok:
                ss["verify_id_rgb"] = rgb
                cv2.imwrite(os.path.join(PHOTO_DIR, f"{ss['verify_sid']}_id.jpg"), bgr)
                x1c, y1c = max(0,x1), max(0,y1)
                x2c, y2c = min(w,x2), min(h,y2)
                crop_bgr = bgr[y1c:y2c, x1c:x2c]
                if crop_bgr.size > 0:
                    if crop_bgr.shape[1] > crop_bgr.shape[0]:
                        crop_bgr = cv2.rotate(crop_bgr, cv2.ROTATE_90_CLOCKWISE)
                    crop_path = os.path.join(PHOTO_DIR, f"{ss['verify_sid']}_id_crop.jpg")
                    cv2.imwrite(crop_path, crop_bgr)
                    ss["verify_id_crop_rgb"] = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                st.success("Saved ID photo + vertical cropped ROI.")

        st.markdown("**Step 2b — Capture LIVE Face (no ROI required)**")
        live_photo = st.camera_input("🎥 Live Face Photo")
        if live_photo is not None:
            bgr = bgr_from_st_image(live_photo)
            rgb = rgb_from_bgr(bgr)
            locs = face_recognition.face_locations(rgb, number_of_times_to_upsample=1, model="hog")
            disp = rgb.copy()
            if len(locs) > 0:
                draw_face_box_rgb(disp, locs[0], (0,255,0), "Live")
                ss["verify_live_rgb"] = rgb
                cv2.imwrite(os.path.join(PHOTO_DIR, f"{ss['verify_sid']}_live.jpg"), bgr)
                st.success("Saved LIVE face photo.")
            else:
                st.warning("No face detected in live photo.")
            st.image(disp, caption="Live face preview", use_container_width=True)

        st.markdown("<hr>", unsafe_allow_html=True)
        ss["verify_threshold"] = st.slider(
            "Threshold (match if distance ≤ 1 - threshold)",
            0.30, 0.70, ss["verify_threshold"], 0.01
        )

        colL, colR = st.columns([1,1])
        with colL:
            if st.button("⬅️ Back to Step 1"):
                reset_verify()
                st.rerun()
        with colR:
            disabled_cmp = (ss.get("verify_id_rgb") is None) or (ss.get("verify_live_rgb") is None)
            if st.button("🔍 Compare", disabled=disabled_cmp):
                id_rgb   = ss["verify_id_rgb"]
                live_rgb = ss["verify_live_rgb"]
                id_locs   = face_recognition.face_locations(id_rgb,   number_of_times_to_upsample=1, model="hog")
                live_locs = face_recognition.face_locations(live_rgb, number_of_times_to_upsample=1, model="hog")
                if len(id_locs) == 0 or len(live_locs) == 0:
                    st.error("No face detected in one of the photos.")
                else:
                    id_enc   = face_recognition.face_encodings(id_rgb,   known_face_locations=id_locs)[0]
                    live_enc = face_recognition.face_encodings(live_rgb, known_face_locations=live_locs)[0]
                    distance = float(face_recognition.face_distance([id_enc], live_enc)[0])
                    ss["verify_distance"] = distance
                    ss["verify_match"] = (distance <= (1 - ss["verify_threshold"]))
                    ss["verify_canvas_rgb"] = side_by_side_canvas(id_rgb, id_locs, live_rgb, live_locs,
                                                                  distance, ss["verify_threshold"])
                    ss["verify_step"] = 3
                    st.rerun()

    # ===== STEP 3 =====
    elif ss["verify_step"] == 3:
        distance = ss.get("verify_distance", 0.0)
        if ss.get("verify_match"):
            st.success(f"🎉 Verification passed! distance={distance:.4f} · similarity~{(1-distance)*100:.1f}%")
        else:
            st.error(f"❌ Verification failed. distance={distance:.4f} · similarity~{(1-distance)*100:.1f}%")

        if "verify_canvas_rgb" in ss:
            st.image(ss["verify_canvas_rgb"], caption="Comparison", use_container_width=True)

        left, spacer, right = st.columns([1,6,1])
        with left:
            if st.button("⬅️ Cancel"):
                reset_verify()
                st.rerun()
        with right:
            continue_enabled = bool(ss.get("verify_match"))
            if st.button("Continue ➡️", disabled=not continue_enabled):
                ss["verify_step"] = 4
                st.rerun()
        if not ss.get("verify_match"):
            if st.button("🔁 Retry (Back to Step 2)"):
                ss["verify_step"] = 2
                st.rerun()

    # ===== STEP 4 =====
    elif ss["verify_step"] == 4:
        st.markdown(
             "<h1 style='color:#22c55e; font-weight:900; text-align:center; margin: 0 0 10px 0;'>🎉 Congratulations!</h1>",
            unsafe_allow_html=True
        )

        st.markdown("""
        <style>
        .final-info {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
            height: 100%;
        }
        .final-name {
            font-size: 2.2rem;
            font-weight: 900;
            letter-spacing: .3px;
            margin: 4px 0 8px 0;
        }
        .final-prog {
            font-size: 1.05rem;
        }
        </style>
        """, unsafe_allow_html=True)

        col_img, col_info = st.columns([1, 1.6])

        with col_img:
            crop_rgb = ss.get("verify_id_crop_rgb")
            if crop_rgb is None:
                crop_path = os.path.join(PHOTO_DIR, f"{ss['verify_sid']}_id_crop.jpg")
                if os.path.exists(crop_path):
                    crop_bgr = cv2.imread(crop_path)
                    if crop_bgr.shape[1] > crop_bgr.shape[0]:
                        crop_bgr = cv2.rotate(crop_bgr, cv2.ROTATE_90_CLOCKWISE)
                    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            if crop_rgb is not None:
                st.image(crop_rgb, width=220)
            else:
                full_rgb = ss.get("verify_id_rgb")
                if full_rgb is None:
                    full_path = os.path.join(PHOTO_DIR, f"{ss['verify_sid']}_id.jpg")
                    if os.path.exists(full_path):
                        full_rgb = cv2.cvtColor(cv2.imread(full_path), cv2.COLOR_BGR2RGB)
                if full_rgb is not None:
                    st.image(full_rgb, width=220)

        with col_info:
            st.markdown("<div class='final-info'>", unsafe_allow_html=True)
            st.markdown(f"<div class='final-name'>{ss.get('verify_name','')}</div>", unsafe_allow_html=True)
            st.markdown("<div class='final-prog'><b>Programme:</b> Bachelor of Software Engineering</div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<hr class='slim'>", unsafe_allow_html=True)
        c1, c2, c3 = st.columns([6,4,2])
        with c3:
            if st.button("Back to Verify ➡️"):
                reset_verify()
                st.rerun()

# ---------------------- List Tab ----------------------
with tab_list:
    st.subheader("Registered Students")
    rows = list_students()
    if not rows:
        st.info("No students registered yet.")
    else:
        col1, col2, col3 = st.columns([3, 4, 2])
        with col1: st.markdown("**Barcode**")
        with col2: st.markdown("**Name**")
        with col3: st.markdown("**Action**")
        st.markdown("<hr>", unsafe_allow_html=True)

        for r in rows:
            barcode, name = r[0], r[1]
            c1, c2, c3 = st.columns([3, 4, 2])
            with c1: st.write(barcode)
            with c2: st.write(name)
            with c3:
                if st.button("❌ Delete", key=f"del_{barcode}"):
                    delete_student(barcode)
                    st.success(f"Deleted {name} ({barcode})")
                    st.rerun()
