"""
Face Recognition Web App using Streamlit and face_recognition library.
Uses PIL instead of OpenCV for image processing.
"""
import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import json
from datetime import datetime
import os
from pathlib import Path
from typing import Optional, Tuple, List
import io
import av
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase

# Try importing face_recognition
try:
    import face_recognition
    FACE_RECOGNITION_AVAILABLE = True
except ImportError:
    st.error("face_recognition is not available. Please install it with: pip install face_recognition")
    FACE_RECOGNITION_AVAILABLE = False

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

def save_face(name: str, encoding: np.ndarray, image: Image.Image, source: str = "webcam") -> bool:
    """Save a new face entry to Excel with thumbnail."""
    try:
        ensure_excel_exists()
        df = load_faces()
        
        # Save thumbnail
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        thumb_name = f"{name}_{timestamp}.jpg"
        thumb_path = THUMBS_DIR / thumb_name
        
        # Create thumbnail
        thumb = image.copy()
        thumb.thumbnail((150, 150))
        thumb.save(str(thumb_path))
        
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

def process_image(image: Image.Image) -> Tuple[Optional[np.ndarray], str]:
    """Process image and return face encoding and error message if any."""
    if not FACE_RECOGNITION_AVAILABLE:
        return None, "face_recognition library is not installed"
    
    try:
        # Convert PIL Image to numpy array
        image_array = np.array(image)
        
        # Detect face locations
        face_locations = face_recognition.face_locations(image_array)
        
        if not face_locations:
            return None, "No face detected in image"
            
        # Get face encodings
        face_encodings = face_recognition.face_encodings(image_array, face_locations)
        
        if not face_encodings:
            return None, "Could not compute face encoding"
            
        return face_encodings[0], ""
        
    except Exception as e:
        return None, f"Error processing image: {str(e)}"

def draw_box_on_image(image: Image.Image, location: tuple, name: str = "Unknown", 
                     confidence: float = 0.0) -> Image.Image:
    """Draw bounding box and label on image using PIL."""
    draw = ImageDraw.Draw(image)
    top, right, bottom, left = location
    
    # Draw box
    color = "green" if name != "Unknown" else "red"
    draw.rectangle([(left, top), (right, bottom)], outline=color, width=2)
    
    # Draw label
    label = f"{name} ({confidence:.2f})"
    draw.text((left, top - 10), label, fill=color)
    
    return image

class VideoTransformer(VideoTransformerBase):
    def __init__(self):
        super().__init__()
        self.known_faces_df = load_faces()
        self.known_encodings = []
        self.known_names = []
        self.frame_count = 0
        self.process_this_frame = True
        
        # Load known encodings
        for _, row in self.known_faces_df.iterrows():
            try:
                encoding = np.array(json.loads(row['encoding']))
                self.known_encodings.append(encoding)
                self.known_names.append(row['name'])
            except:
                continue
    
    def transform(self, frame):
        try:
            img = frame.to_ndarray(format="bgr24")
            
            if not FACE_RECOGNITION_AVAILABLE:
                return av.VideoFrame.from_ndarray(img, format="bgr24")
        except Exception as e:
            st.error(f"Error processing frame: {str(e)}")
            return None
        
        # Convert to RGB
        rgb_frame = Image.fromarray(img[..., ::-1])  # BGR to RGB
        rgb_array = np.array(rgb_frame)
        
        # Find faces in current frame
        face_locations = face_recognition.face_locations(rgb_array)
        face_encodings = face_recognition.face_encodings(rgb_array, face_locations)
        
        # Process each face
        for face_location, face_encoding in zip(face_locations, face_encodings):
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
                    
                    # Log recognition to Excel
                    current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    recognition_df = pd.DataFrame({
                        'name': [name],
                        'confidence': [confidence],
                        'timestamp': [current_time],
                        'type': ['live_recognition']
                    })
                    
                    # Load existing log or create new one
                    log_path = DATA_DIR / 'recognition_log.xlsx'
                    try:
                        if log_path.exists():
                            existing_log = pd.read_excel(log_path)
                            recognition_df = pd.concat([existing_log, recognition_df], ignore_index=True)
                    except Exception as e:
                        st.error(f"Error updating log: {str(e)}")
                    
                    # Save updated log
                    recognition_df.to_excel(log_path, index=False)
                    
                    # Update session state for display
                    if 'last_recognition' not in st.session_state:
                        st.session_state.last_recognition = []
                    st.session_state.last_recognition.append({
                        'name': name,
                        'confidence': confidence,
                        'timestamp': current_time
                    })
                    # Keep only last 5 recognitions
                    st.session_state.last_recognition = st.session_state.last_recognition[-5:]
                else:
                    st.session_state.unknown_count += 1
            
            # Draw box and label using PIL
            rgb_frame = draw_box_on_image(rgb_frame, face_location, name, confidence)
        
        # Convert back to BGR for display
        output_array = np.array(rgb_frame)[..., ::-1]
        return av.VideoFrame.from_ndarray(output_array, format="bgr24")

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

# Show dependency status
st.sidebar.write("### System Status")
if not FACE_RECOGNITION_AVAILABLE:
    st.sidebar.error("⚠️ face_recognition not available")
else:
    st.sidebar.success("✓ All dependencies loaded")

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
            # Open image using PIL
            image = Image.open(img_file).convert('RGB')
            
            encoding, error = process_image(image)
            
            if encoding is not None:
                if save_face(name, encoding, image):
                    st.success(f"✓ Successfully enrolled {name}")
            else:
                st.error(error)

# Tab 2: Admin Upload
with tab2:
    st.header("⬆️ Admin Upload")
    
    uploaded_file = st.file_uploader("Choose photo", type=['jpg', 'jpeg', 'png'])
    upload_name = st.text_input("Enter name for uploaded photo")
    
    if uploaded_file and upload_name:
        # Open image using PIL
        image = Image.open(uploaded_file).convert('RGB')
        
        encoding, error = process_image(image)
        
        if encoding is not None:
            if save_face(upload_name, encoding, image, "Admin Upload"):
                st.success(f"✓ Successfully enrolled {upload_name}")
        else:
            st.error(error)

# Tab 3: Recognition Dashboard
with tab3:
    st.header("🎯 Recognition Dashboard")
    
    if not FACE_RECOGNITION_AVAILABLE:
        st.error("⚠️ face_recognition library is required for this feature")
    else:
        # Webcam feed with recognition
        webrtc_ctx = webrtc_streamer(
            key="recognition",
            video_transformer_factory=VideoTransformer,
            media_stream_constraints={
                "video": {
                    "width": {"min": 640, "ideal": 1280},
                    "height": {"min": 480, "ideal": 720},
                    "frameRate": {"ideal": 30}
                },
                "audio": False
            },
            async_processing=True,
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
        
        # Display recent recognitions
        st.write("### Recent Recognitions")
        if 'last_recognition' in st.session_state and st.session_state.last_recognition:
            for recognition in reversed(st.session_state.last_recognition):
                st.write(f"✓ **{recognition['name']}** recognized at {recognition['timestamp']} "
                        f"(confidence: {recognition['confidence']:.2%})")
        
        # Display recognition log
        if st.checkbox("Show Full Recognition Log"):
            log_path = DATA_DIR / 'recognition_log.xlsx'
            if log_path.exists():
                log_df = pd.read_excel(log_path)
                st.write("### Recognition Log")
                st.dataframe(log_df)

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