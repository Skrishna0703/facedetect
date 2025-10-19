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

def ensure_excel_exists():
    """Create Excel file with proper columns if it doesn't exist."""
    if not EXCEL_PATH.exists():
        df = pd.DataFrame(columns=['name', 'encoding', 'timestamp', 'source', 'thumbnail'])
        df.to_excel(EXCEL_PATH, index=False)

def load_faces() -> pd.DataFrame:
    """Load face database from Excel file."""
    ensure_excel_exists()
    try:
        return pd.read_excel(EXCEL_PATH)
    except Exception as e:
        st.error(f"Error loading faces: {str(e)}")
        return pd.DataFrame(columns=['name', 'encoding', 'timestamp', 'source', 'thumbnail'])

def save_face(name: str, encoding: np.ndarray, image: np.ndarray, source: str = "webcam") -> bool:
    """Save a new face entry to Excel with thumbnail."""
    try:
        ensure_excel_exists()
        df = load_faces()
        
        # Save thumbnail
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        thumb_name = f"{name}_{timestamp}.jpg"
        thumb_path = THUMBS_DIR / thumb_name
        
        # Resize image for thumbnail
        height, width = image.shape[:2]
        max_size = 150
        if height > width:
            new_height = max_size
            new_width = int(width * (max_size / height))
        else:
            new_width = max_size
            new_height = int(height * (max_size / width))
        
        thumbnail = cv2.resize(image, (new_width, new_height))
        cv2.imwrite(str(thumb_path), thumbnail)
        
        # Save to Excel
        new_record = {
            'name': name,
            'encoding': json.dumps(encoding.tolist()),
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

def process_image(image: np.ndarray) -> Tuple[Optional[np.ndarray], str]:
    """Process image and return face encoding and error message if any."""
    try:
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Detect face locations
        face_locations = face_recognition.face_locations(rgb_image)
        
        if not face_locations:
            return None, "No face detected in image"
            
        # Get face encodings
        face_encodings = face_recognition.face_encodings(rgb_image, face_locations)
        
        if not face_encodings:
            return None, "Could not compute face encoding"
            
        return face_encodings[0], ""
        
    except Exception as e:
        return None, f"Error processing image: {str(e)}"

class VideoTransformer(VideoTransformerBase):
    def __init__(self):
        self.known_faces_df = load_faces()
        self.known_encodings = []
        self.known_names = []
        
        # Load known encodings
        for _, row in self.known_faces_df.iterrows():
            try:
                encoding = np.array(json.loads(row['encoding']))
                self.known_encodings.append(encoding)
                self.known_names.append(row['name'])
            except:
                continue
    
    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")
        
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Find faces in current frame
        face_locations = face_recognition.face_locations(rgb_frame)
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
        
        # Process each face
        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            matches = face_recognition.compare_faces(self.known_encodings, face_encoding, 
                                                   tolerance=st.session_state.threshold)
            name = "Unknown"
            confidence = 0.0
            
            if True in matches:
                # Find best match
                face_distances = face_recognition.face_distance(self.known_encodings, face_encoding)
                best_match_index = np.argmin(face_distances)
                confidence = 1 - face_distances[best_match_index]
                
                if matches[best_match_index]:
                    name = self.known_names[best_match_index]
                    st.session_state.recognized_count += 1
                else:
                    st.session_state.unknown_count += 1
                    
            # Draw box and label
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(img, (left, top), (right, bottom), color, 2)
            cv2.putText(img, f"{name} ({confidence:.2f})", 
                       (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.6, color, 2)
        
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
            bytes_data = img_file.getvalue()
            img_array = np.frombuffer(bytes_data, np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            
            encoding, error = process_image(img)
            
            if encoding is not None:
                if save_face(name, encoding, img):
                    st.success(f"✓ Successfully enrolled {name}")
            else:
                st.error(error)

# Tab 2: Admin Upload
with tab2:
    st.header("⬆️ Admin Upload")
    
    uploaded_file = st.file_uploader("Choose photo", type=['jpg', 'jpeg', 'png'])
    upload_name = st.text_input("Enter name for uploaded photo")
    
    if uploaded_file and upload_name:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        encoding, error = process_image(img)
        
        if encoding is not None:
            if save_face(upload_name, encoding, img, "Admin Upload"):
                st.success(f"✓ Successfully enrolled {upload_name}")
        else:
            st.error(error)

# Tab 3: Recognition Dashboard
with tab3:
    st.header("🎯 Recognition Dashboard")
    
    # Webcam feed with recognition
    webrtc_ctx = webrtc_streamer(
        key="recognition",
        video_transformer_factory=VideoTransformer,
        media_stream_constraints={"video": True, "audio": False},
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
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
                    # Remove thumbnail
                    if thumb_path.exists():
                        thumb_path.unlink()
                    
                    # Remove from Excel
                    df = df.drop(idx)
                    df.to_excel(EXCEL_PATH, index=False)
                    st.experimental_rerun()
        
        # Export button
        st.download_button(
            "Download Database",
            df.to_excel(index=False).getvalue(),
            "faces.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
    else:
        st.info("No faces stored in the database yet.")