"""
Face Recognition Web App using Streamlit and OpenCV.
Simplified version without MediaPipe dependency.
"""
import streamlit as st
import numpy as np
import pandas as pd
import cv2
from PIL import Image, ImageDraw
import json
from datetime import datetime
import os
from pathlib import Path
from typing import Optional, Tuple, List
import io
import threading
import time
import av
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase

# Initialize OpenCV Face Detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Constants and Setup
APP_DIR = Path(__file__).parent
DATA_DIR = APP_DIR / "data"
EXCEL_PATH = DATA_DIR / "faces.xlsx"
FACES_DIR = DATA_DIR / "faces"
THUMBS_DIR = DATA_DIR / "thumbnails"

# Create necessary directories
DATA_DIR.mkdir(exist_ok=True)
FACES_DIR.mkdir(exist_ok=True)
THUMBS_DIR.mkdir(exist_ok=True)

def ensure_excel_exists():
    """Create Excel file with proper columns if it doesn't exist."""
    if not EXCEL_PATH.exists():
        df = pd.DataFrame(columns=['name', 'face_features', 'timestamp', 'source', 'thumbnail'])
        df.to_excel(EXCEL_PATH, index=False)

def load_faces() -> pd.DataFrame:
    """Load face database from Excel file."""
    ensure_excel_exists()
    try:
        return pd.read_excel(EXCEL_PATH)
    except Exception as e:
        st.error(f"Error loading faces: {str(e)}")
        return pd.DataFrame(columns=['name', 'face_features', 'timestamp', 'source', 'thumbnail'])

def get_face_features(face_image: np.ndarray) -> Optional[np.ndarray]:
    """Extract face features using OpenCV."""
    try:
        # Convert to grayscale
        gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) == 0:
            return None
            
        # Get the largest face
        x, y, w, h = max(faces, key=lambda x: x[2] * x[3])
        
        # Extract face region and resize
        face_region = face_image[y:y+h, x:x+w]
        face_region = cv2.resize(face_region, (128, 128))
        
        # Convert to grayscale and flatten as feature vector
        features = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY).flatten()
        
        # Normalize features
        features = features / 255.0
        
        return features
        
    except Exception as e:
        st.error(f"Error getting face features: {str(e)}")
        return None

def save_face(name: str, face_image: np.ndarray, source: str = "webcam") -> bool:
    """Save a new face entry to Excel with thumbnail."""
    try:
        ensure_excel_exists()
        df = load_faces()
        
        # Get face features
        features = get_face_features(face_image)
        if features is None:
            return False
            
        # Save face image
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        face_name = f"{name}_{timestamp}.jpg"
        face_path = FACES_DIR / face_name
        cv2.imwrite(str(face_path), face_image)
        
        # Create and save thumbnail
        thumb = Image.fromarray(cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB))
        thumb.thumbnail((150, 150))
        thumb_name = f"{name}_{timestamp}_thumb.jpg"
        thumb_path = THUMBS_DIR / thumb_name
        thumb.save(str(thumb_path))
        
        # Save to Excel
        new_record = {
            'name': name,
            'face_features': json.dumps(features.tolist()),
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'source': source,
            'thumbnail': thumb_name
        }
        
        df = pd.concat([df, pd.DataFrame([new_record])], ignore_index=True)
        df.to_excel(EXCEL_PATH, index=False)
        return True
        
    except Exception as e:
        st.error(f"Error saving face: {str(e)}")
        return False

def compare_faces(known_features: np.ndarray, face_features: np.ndarray, threshold: float = 0.6) -> float:
    """Compare two face feature sets and return similarity score."""
    # Using cosine similarity
    similarity = np.dot(known_features, face_features) / (np.linalg.norm(known_features) * np.linalg.norm(face_features))
    return similarity

class VideoTransformer(VideoTransformerBase):
    def __init__(self):
        self.known_faces_df = load_faces()
        self.known_features = []
        self.known_names = []
        
        # Load known features
        for _, row in self.known_faces_df.iterrows():
            try:
                features = np.array(json.loads(row['face_features']))
                self.known_features.append(features)
                self.known_names.append(row['name'])
            except:
                continue
    
    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        for (x, y, w, h) in faces:
            # Extract and process face
            face_region = img[y:y+h, x:x+w]
            if face_region.size > 0:
                features = get_face_features(face_region)
                
                if features is not None:
                    # Compare with known faces
                    max_similarity = 0
                    recognized_name = "Unknown"
                    
                    for known_features, known_name in zip(self.known_features, self.known_names):
                        similarity = compare_faces(known_features, features, st.session_state.threshold)
                        if similarity > max_similarity:
                            max_similarity = similarity
                            recognized_name = known_name
                    
                    # Draw rectangle and name
                    color = (0, 255, 0) if recognized_name != "Unknown" else (0, 0, 255)
                    cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
                    
                    # Add name and confidence
                    label = f"{recognized_name} ({max_similarity:.2f})"
                    cv2.putText(img, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    
                    # Update statistics
                    if recognized_name != "Unknown":
                        st.session_state.recognized_count += 1
                    else:
                        st.session_state.unknown_count += 1
        
        return av.VideoFrame.from_ndarray(img, format="bgr24")

# Initialize session state
if 'recognized_count' not in st.session_state:
    st.session_state.recognized_count = 0
if 'unknown_count' not in st.session_state:
    st.session_state.unknown_count = 0
if 'threshold' not in st.session_state:
    st.session_state.threshold = 0.6

# Main UI
st.set_page_config(page_title="Face Recognition System", layout="wide")
st.title("Face Recognition System")

# Sidebar
st.sidebar.title("Settings")
st.session_state.threshold = st.sidebar.slider(
    "Recognition Threshold", 
    min_value=0.3, 
    max_value=0.95, 
    value=0.6,
    help="Lower value = more permissive, Higher value = more strict"
)

st.sidebar.info(
    "📸 Tips:\n"
    "- Ensure good lighting\n"
    "- Face the camera directly\n"
    "- Keep still while capturing"
)

# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "Record Face",
    "Admin Upload",
    "Recognition Dashboard",
    "Manage Data"
])

# Tab 1: Record Face
with tab1:
    st.header("📸 Record Face")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        img_file = st.camera_input("Take a photo")
    
    with col2:
        name = st.text_input("Enter name")
        
        if img_file and name:
            # Convert to OpenCV format
            image = Image.open(img_file)
            image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            if save_face(name, image_cv):
                st.success(f"✓ Successfully enrolled {name}")
            else:
                st.error("No face detected in the image")

# Tab 2: Admin Upload
with tab2:
    st.header("⬆️ Admin Upload")
    
    uploaded_file = st.file_uploader("Choose photo", type=['jpg', 'jpeg', 'png'])
    upload_name = st.text_input("Enter name for uploaded photo")
    
    if uploaded_file and upload_name:
        # Convert to OpenCV format
        image = Image.open(uploaded_file)
        image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        if save_face(upload_name, image_cv, "Admin Upload"):
            st.success(f"✓ Successfully enrolled {upload_name}")
        else:
            st.error("No face detected in the image")

# Tab 3: Recognition Dashboard
with tab3:
    st.header("🎯 Recognition Dashboard")
    
    # Webcam feed with recognition (OpenCV-based)
    st.write("### 🎥 Recognition (OpenCV)")

    # Controls to start/stop capture
    col_start, col_stop = st.columns([1, 1])

    if 'rec_running' not in st.session_state:
        st.session_state.rec_running = False
    if 'rec_thread' not in st.session_state:
        st.session_state.rec_thread = None
    if 'last_frame' not in st.session_state:
        st.session_state.last_frame = None
    if 'recognized_records' not in st.session_state:
        st.session_state.recognized_records = []

    # Load known faces into memory once
    if 'known_features' not in st.session_state:
        st.session_state.known_features = []
        st.session_state.known_names = []
        df_known = load_faces()
        for _, row in df_known.iterrows():
            try:
                feats = np.array(json.loads(row['face_features']))
                st.session_state.known_features.append(feats)
                st.session_state.known_names.append(row['name'])
            except Exception:
                continue

    def capture_loop(cam_index=0):
        cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            st.session_state.rec_running = False
            return

        while st.session_state.rec_running:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            # Process frame: detect faces and compare
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)

            for (x, y, w, h) in faces:
                face_region = frame[y:y+h, x:x+w]
                if face_region.size == 0:
                    continue

                features = get_face_features(face_region)
                recognized_name = "Unknown"
                max_similarity = 0.0

                if features is not None and len(st.session_state.known_features) > 0:
                    for kf, kn in zip(st.session_state.known_features, st.session_state.known_names):
                        try:
                            sim = compare_faces(kf, features, st.session_state.threshold)
                        except Exception:
                            sim = 0
                        if sim > max_similarity:
                            max_similarity = sim
                            recognized_name = kn

                # Decide recognized based on threshold
                if max_similarity >= st.session_state.threshold:
                    color = (0, 255, 0)
                    st.session_state.recognized_count += 1
                else:
                    color = (0, 0, 255)
                    st.session_state.unknown_count += 1
                    recognized_name = "Unknown"

                # Draw rectangle and label
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                label = f"{recognized_name} ({max_similarity:.2f})"
                cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                # Record recognition event
                try:
                    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                except Exception:
                    timestamp = ""

                source = "webcam"
                st.session_state.recognized_records.insert(0, {
                    'Detected Name': recognized_name,
                    'Confidence %': f"{max_similarity*100:.1f}",
                    'Timestamp': timestamp,
                    'Source': source
                })
                # keep recent 200
                if len(st.session_state.recognized_records) > 200:
                    st.session_state.recognized_records = st.session_state.recognized_records[:200]

            # Save last frame (convert BGR to RGB for Streamlit)
            try:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            except Exception:
                rgb = frame
            st.session_state.last_frame = rgb

            time.sleep(0.02)

        cap.release()

    # Start/Stop buttons
    with col_start:
        if st.button("Start"):
            if not st.session_state.rec_running:
                st.session_state.rec_running = True
                # reset counters
                st.session_state.recognized_count = 0
                st.session_state.unknown_count = 0
                st.session_state.recognized_records = []
                t = threading.Thread(target=capture_loop, args=(0,), daemon=True)
                st.session_state.rec_thread = t
                t.start()
    with col_stop:
        if st.button("Stop"):
            st.session_state.rec_running = False

    # Display streamed frame and table
    placeholder = st.empty()
    img_col, table_col = st.columns([3, 1])
    with img_col:
        if st.session_state.last_frame is not None:
            placeholder.image(st.session_state.last_frame, channels='RGB')
        else:
            placeholder.info("Camera not started. Click Start to begin.")

    with table_col:
        st.write("### Real-time Recognitions")
        if len(st.session_state.recognized_records) > 0:
            st.dataframe(pd.DataFrame(st.session_state.recognized_records))
        else:
            st.info("No recognitions yet.")
    
    # Stats display
    col1, col2, col3 = st.columns(3)
    
    with col1:
        total_faces = len(load_faces())
        st.metric("Total Stored", total_faces)
    with col2:
        st.metric("Recognized", st.session_state.recognized_count)
    with col3:
        st.metric("Unknown", st.session_state.unknown_count)

# Tab 4: Manage Data
with tab4:
    st.header("🗄️ Manage Data")
    
    df = load_faces()
    
    if len(df) > 0:
        # Display faces in grid
        st.write("### Stored Faces")
        cols = st.columns(4)
        
        for idx, row in df.iterrows():
            with cols[idx % 4]:
                # Display thumbnail
                thumb_path = THUMBS_DIR / row['thumbnail']
                if thumb_path.exists():
                    st.image(str(thumb_path), caption=row['name'])
                
                st.write(f"**{row['name']}**")
                st.write(f"Added: {row['timestamp']}")
                st.write(f"Source: {row['source']}")
                
                # Delete button
                if st.button(f"Delete {row['name']}", key=f"del_{idx}"):
                    # Remove thumbnail and face image
                    if thumb_path.exists():
                        thumb_path.unlink()
                    
                    # Remove from Excel
                    df = df.drop(idx)
                    df.to_excel(EXCEL_PATH, index=False)
                    st.rerun()
        
        # Export button
        output = io.BytesIO()
        df.to_excel(output, index=False)
        output.seek(0)
        st.download_button(
            "Download Database",
            output,
            "faces.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
    else:
        st.info("No faces stored in the database yet.")