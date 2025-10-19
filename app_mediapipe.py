"""
Face Recognition Web App using Streamlit and MediaPipe.
A lighter alternative to face_recognition library.
"""
import streamlit as st
import numpy as np
import pandas as pd
import mediapipe as mp
import cv2
from PIL import Image, ImageDraw
import json
from datetime import datetime
import os
from pathlib import Path
from typing import Optional, Tuple, List
import io
import av
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase

# Initialize MediaPipe Face Detection
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils
face_detection = mp_face_detection.FaceDetection(
    model_selection=1,  # 0 for short-range, 1 for long-range
    min_detection_confidence=0.5
)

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
        df = pd.DataFrame(columns=['name', 'face_embedding', 'timestamp', 'source', 'thumbnail'])
        df.to_excel(EXCEL_PATH, index=False)

def load_faces() -> pd.DataFrame:
    """Load face database from Excel file."""
    ensure_excel_exists()
    try:
        return pd.read_excel(EXCEL_PATH)
    except Exception as e:
        st.error(f"Error loading faces: {str(e)}")
        return pd.DataFrame(columns=['name', 'face_embedding', 'timestamp', 'source', 'thumbnail'])

def get_face_embedding(face_image: np.ndarray) -> Optional[np.ndarray]:
    """Extract face embedding using MediaPipe Face Detection."""
    try:
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
        
        # Detect faces
        results = face_detection.process(rgb_image)
        
        if not results.detections:
            return None
            
        # Get the first face detection
        detection = results.detections[0]
        
        # Extract face location and convert to embedding
        bbox = detection.location_data.relative_bounding_box
        h, w, _ = face_image.shape
        x, y, width, height = int(bbox.xmin * w), int(bbox.ymin * h), int(bbox.width * w), int(bbox.height * h)
        
        # Extract face region and resize
        face_region = face_image[y:y+height, x:x+width]
        face_region = cv2.resize(face_region, (128, 128))  # Standardize size
        
        # Convert to grayscale and flatten as a simple embedding
        embedding = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY).flatten()
        
        # Normalize the embedding
        embedding = embedding / 255.0
        
        return embedding
        
    except Exception as e:
        st.error(f"Error getting face embedding: {str(e)}")
        return None

def save_face(name: str, face_image: np.ndarray, source: str = "webcam") -> bool:
    """Save a new face entry to Excel with thumbnail."""
    try:
        ensure_excel_exists()
        df = load_faces()
        
        # Get face embedding
        embedding = get_face_embedding(face_image)
        if embedding is None:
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
            'face_embedding': json.dumps(embedding.tolist()),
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

def compare_faces(known_embedding: np.ndarray, face_embedding: np.ndarray, threshold: float = 0.6) -> float:
    """Compare two face embeddings and return similarity score."""
    # Using Euclidean distance for similarity
    distance = np.linalg.norm(known_embedding - face_embedding)
    similarity = 1 / (1 + distance)  # Convert distance to similarity score
    return similarity

class VideoTransformer(VideoTransformerBase):
    def __init__(self):
        self.known_faces_df = load_faces()
        self.known_embeddings = []
        self.known_names = []
        
        # Load known embeddings
        for _, row in self.known_faces_df.iterrows():
            try:
                embedding = np.array(json.loads(row['face_embedding']))
                self.known_embeddings.append(embedding)
                self.known_names.append(row['name'])
            except:
                continue
    
    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")
        
        # Convert BGR to RGB for MediaPipe
        rgb_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Detect faces
        results = face_detection.process(rgb_image)
        
        if results.detections:
            for detection in results.detections:
                # Get face location
                bbox = detection.location_data.relative_bounding_box
                h, w, _ = img.shape
                x, y, width, height = int(bbox.xmin * w), int(bbox.ymin * h), int(bbox.width * w), int(bbox.height * h)
                
                # Extract and process face
                face_region = img[y:y+height, x:x+width]
                if face_region.size > 0:  # Check if face region is valid
                    embedding = get_face_embedding(face_region)
                    
                    if embedding is not None:
                        # Compare with known faces
                        max_similarity = 0
                        recognized_name = "Unknown"
                        
                        for known_embedding, known_name in zip(self.known_embeddings, self.known_names):
                            similarity = compare_faces(known_embedding, embedding, st.session_state.threshold)
                            if similarity > max_similarity:
                                max_similarity = similarity
                                recognized_name = known_name
                        
                        # Draw rectangle and name
                        color = (0, 255, 0) if recognized_name != "Unknown" else (0, 0, 255)
                        cv2.rectangle(img, (x, y), (x + width, y + height), color, 2)
                        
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
    
    # Webcam feed with recognition
    webrtc_ctx = webrtc_streamer(
        key="recognition",
        video_transformer_factory=VideoTransformer,
        media_stream_constraints={"video": True, "audio": False},
        rtc_configuration={
            "iceServers": [
                {"urls": ["stun:stun.l.google.com:19302"]},
                {"urls": ["stun:stun1.l.google.com:19302"]}
            ]
        }
    )
    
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