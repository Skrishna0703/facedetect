import streamlit as st
import numpy as np
import pandas as pd
import cv2
import face_recognition
import json
from datetime import datetime
import os
from pathlib import Path
from typing import Optional, Tuple, List
import io
import av
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase

# Constants and Setup
APP_DIR = Path(__file__).parent
DATA_DIR = APP_DIR / "data"
EXCEL_PATH = DATA_DIR / "faces.xlsx"
THUMBS_DIR = DATA_DIR / "thumbnails"

# Create necessary directories
DATA_DIR.mkdir(exist_ok=True)
THUMBS_DIR.mkdir(exist_ok=True)
    from insightface.app import FaceAnalysis
    import insightface
    INSIGHTFACE_AVAILABLE = True
except Exception:
    INSIGHTFACE_AVAILABLE = False
    FaceAnalysis = None

# streamlit-webrtc is optional for real-time stream
try:
    from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
    STREAMLIT_WEBRTC_AVAILABLE = True
except Exception:
    STREAMLIT_WEBRTC_AVAILABLE = False
    VideoTransformerBase = object
    webrtc_streamer = None

# Constants
BASE_DIR = Path(__file__).parent
FACES_XLSX = str(BASE_DIR / "faces.xlsx")
EMBEDDING_COL = "embedding"
THUMBS_DIR = str(BASE_DIR / "thumbs")

st.set_page_config(page_title="ArcFace Recognition", layout="wide")

# Model helpers
def get_face_analysis(det_size=(640, 640), ctx_id=0):
    if not INSIGHTFACE_AVAILABLE:
        return None
    app = FaceAnalysis(name="antelope")
    app.prepare(ctx_id=ctx_id, det_size=det_size)
    return app


def detect_and_get_embedding(app, img_rgb):
    if app is None:
        raise RuntimeError("InsightFace is not available")
    faces = app.get(img_rgb)
    if not faces:
        return None
    face = faces[0]
    return np.array(face.normed_embedding)

# UI
st.title("ArcFace Face Recognition")

# Sidebar settings
st.sidebar.header("Settings")
threshold = st.sidebar.slider("Recognition threshold (cosine)", 0.3, 0.95, 0.6, 0.01)
det_size_choice = st.sidebar.selectbox("Detection size", [320, 640, 1024], index=1)
use_gpu = st.sidebar.checkbox("Use GPU (if available)", value=False)

# Prepare model if available
ctx_id = 0 if use_gpu else -1
model = None
if INSIGHTFACE_AVAILABLE:
    with st.spinner("Loading ArcFace model (this may take a while)..."):
        try:
            model = get_face_analysis(det_size=(det_size_choice, det_size_choice), ctx_id=ctx_id)
        except Exception as e:
            st.error(f"Failed to load ArcFace model: {e}")
            model = None
else:
    st.sidebar.warning("insightface is not installed. Enrollment and recognition will be disabled.")

# Tabs
tabs = st.tabs(["Record Face", "Real-time Dashboard", "Manage / Export"])

# --- Record Face Tab ---
with tabs[0]:
    st.header("Record / Enroll Face")
    img_file = st.camera_input("Capture face")
    if img_file is not None:
        img_rgb = None
        try:
            img_bytes = img_file.getvalue()
            if CV2_AVAILABLE:
                file_bytes = np.frombuffer(img_bytes, np.uint8)
                img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            elif Image is not None:
                pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                img_rgb = np.array(pil_img)
            if img_rgb is not None:
                st.image(img_rgb, caption="Captured", use_column_width=True)
        except Exception:
            st.write("Captured image (preview unavailable)")

        name = st.text_input("Name")
        if st.button("Save Face"):
            if not name:
                st.error("Please enter a name")
            else:
                if model is None:
                    st.error("ArcFace model not available. Cannot extract embedding.")
                else:
                    with st.spinner("Extracting embedding..."):
                        try:
                            emb = detect_and_get_embedding(model, img_rgb)
                        except Exception as e:
                            st.error(f"Embedding extraction failed: {e}")
                            emb = None
                        if emb is None:
                            st.error("No face detected in the image. Try again.")
                        else:
                            save_face(name, emb, BASE_DIR, FACES_XLSX)
                            st.success(f"Saved face for {name}")

# --- Real-time Dashboard ---
with tabs[1]:
    st.header("Real-time Recognition")
    if not STREAMLIT_WEBRTC_AVAILABLE:
        st.warning("streamlit-webrtc is not installed. Real-time webcam stream disabled.")
        st.info("Install with: pip install streamlit-webrtc")
    else:
        faces_df = load_faces(FACES_XLSX)
        embeddings = embeddings_from_df(faces_df)

        total_stored = len(embeddings)
        st.metric("Total stored faces", total_stored)

        class VideoTransformer(VideoTransformerBase):
            def __init__(self, model=None, embeddings=None, threshold=0.6):
                self.model = model
                self.embeddings = embeddings or []
                self.threshold = threshold
                self.recognized = 0
                self.unknown = 0

            def transform(self, frame):
                img = frame.to_ndarray(format="bgr24")
                # convert to RGB
                if CV2_AVAILABLE:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                else:
                    img_rgb = img[:, :, ::-1]
                if self.model is None:
                    return img
                faces = self.model.get(img_rgb)
                for face in faces:
                    box = face.bbox.astype(int)
                    x1, y1, x2, y2 = box[0], box[1], box[2], box[3]
                    emb = face.normed_embedding
                    best_name = "Unknown"
                    best_score = -1.0
                    for name, db_emb, ts in self.embeddings:
                        score = cosine_similarity(emb, db_emb)
                        if score > best_score:
                            best_score = score
                            best_name = name
                    if best_score >= self.threshold:
                        label = f"{best_name}: {best_score:.3f}"
                        color = (0,255,0)
                        self.recognized += 1
                    else:
                        label = f"Unknown: {best_score:.3f}"
                        color = (0,0,255)
                        self.unknown += 1
                    # draw only if cv2 available
                    if CV2_AVAILABLE:
                        cv2.rectangle(img, (x1,y1), (x2,y2), color, 2)
                        cv2.putText(img, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                return img

        # create a factory capturing current model, embeddings and threshold so transformer has access
        def factory():
            return VideoTransformer(model=model, embeddings=embeddings, threshold=threshold)

        webrtc_ctx = webrtc_streamer(key="arcface", video_transformer_factory=factory, media_stream_constraints={"video": True, "audio": False})

        # Live stats display (one-shot refresh)
        if webrtc_ctx.video_transformer:
            vt = webrtc_ctx.video_transformer
            st.metric("Recognized (since start)", vt.recognized)
            st.metric("Unknown (since start)", vt.unknown)
        else:
            st.info("Start the stream to see live recognition stats")

# --- Manage / Export Tab ---
with tabs[2]:
    st.header("Manage / Export Faces")
    df = load_faces(FACES_XLSX)
    st.write(df[["name", "timestamp"]])

    # Delete
    to_delete = st.multiselect("Select rows to delete (by index)", options=list(df.index), format_func=lambda x: f"{x}: {df.at[x,'name']} ({df.at[x,'timestamp']})")
    if st.button("Delete selected"):
        if to_delete:
            df = df.drop(index=to_delete)
            df.to_excel(FACES_XLSX, index=False)
            st.success("Deleted selected rows")
            st.experimental_rerun()

    # Download
    if os.path.exists(FACES_XLSX):
        with open(FACES_XLSX, "rb") as f:
            st.download_button("Download faces.xlsx", data=f, file_name="faces.xlsx")
    else:
        st.info("No faces.xlsx file yet. Save a face first to create it.")

    st.markdown("---")
    st.write("Embeddings preview (first 5)")
    preview = df.head(5).copy()
    if EMBEDDING_COL in preview.columns:
        preview[EMBEDDING_COL] = preview[EMBEDDING_COL].astype(str).str[:80]
    st.write(preview)
