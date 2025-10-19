"""
Helper functions for face recognition app.
Handles face detection, embedding extraction, and data management.
"""
import os
import json
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Optional, Tuple, List, Dict, Any

# Global flags for optional dependencies
INSIGHTFACE_AVAILABLE = False
CV2_AVAILABLE = False

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    print("OpenCV not available. Some features will be limited.")

try:
    import insightface
    INSIGHTFACE_AVAILABLE = True
except ImportError:
    print("InsightFace not available. Face recognition features will be disabled.")

class FaceHelper:
    def __init__(self, excel_path: str = "faces.xlsx"):
        """Initialize the face helper with path to Excel database."""
        self.excel_path = excel_path
        self.face_app = None
        self.model_ready = False
        
        if INSIGHTFACE_AVAILABLE:
            try:
                self.face_app = insightface.app.FaceAnalysis(name="buffalo_l")
                self.face_app.prepare(ctx_id=0, det_size=(640, 640))
                self.model_ready = True
            except Exception as e:
                print(f"Error initializing face model: {str(e)}")
                self.model_ready = False
    
    def ensure_excel_exists(self) -> None:
        """Create Excel file with proper columns if it doesn't exist."""
        if not os.path.exists(self.excel_path):
            df = pd.DataFrame(columns=['Name', 'Embedding', 'Timestamp', 'Source'])
            df.to_excel(self.excel_path, index=False)
    
    def load_faces(self) -> pd.DataFrame:
        """Load face database from Excel file."""
        self.ensure_excel_exists()
        return pd.read_excel(self.excel_path)
    
    def save_face(self, name: str, embedding: np.ndarray, source: str) -> bool:
        """Save a new face entry to the Excel database."""
        try:
            self.ensure_excel_exists()
            df = self.load_faces()
            
            # Convert embedding to JSON-compatible format
            embedding_json = json.dumps(embedding.tolist())
            
            new_record = pd.DataFrame({
                'Name': [name],
                'Embedding': [embedding_json],
                'Timestamp': [datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
                'Source': [source]
            })
            
            df = pd.concat([df, new_record], ignore_index=True)
            df.to_excel(self.excel_path, index=False)
            return True
        except Exception as e:
            print(f"Error saving face: {str(e)}")
            return False
    
    @staticmethod
    def embeddings_from_df(df: pd.DataFrame) -> List[np.ndarray]:
        """Convert embedding JSONs from DataFrame back to numpy arrays."""
        embeddings = []
        for emb_json in df['Embedding']:
            try:
                emb = np.array(json.loads(emb_json))
                embeddings.append(emb)
            except:
                print(f"Error parsing embedding: {emb_json[:50]}...")
        return embeddings
    
    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Compute normalized cosine similarity between two embeddings."""
        a = a.flatten()
        b = b.flatten()
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    
    def detect_and_get_embedding(self, img: np.ndarray) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        """
        Detect largest face in image and return its normalized embedding.
        Returns (embedding, face_info) tuple. If no face found, returns (None, {}).
        """
        if not (self.model_ready and INSIGHTFACE_AVAILABLE):
            return None, {'error': 'Face recognition model not available'}
            
        try:
            # Detect faces
            faces = self.face_app.get(img)
            
            if not faces:
                return None, {'error': 'No face detected'}
            
            # Get largest face by bbox area
            largest_face = max(faces, key=lambda x: 
                (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
            
            # Get normalized embedding
            embedding = largest_face.embedding
            embedding = embedding / np.linalg.norm(embedding)
            
            face_info = {
                'bbox': largest_face.bbox.tolist(),
                'kps': largest_face.kps.tolist(),
                'det_score': float(largest_face.det_score)
            }
            
            return embedding, face_info
            
        except Exception as e:
            return None, {'error': f'Error detecting face: {str(e)}'}
    
    def find_matching_face(self, embedding: np.ndarray, threshold: float = 0.6) -> Tuple[Optional[str], float]:
        """
        Find matching face in database using cosine similarity.
        Returns (name, similarity) tuple. If no match found, returns (None, 0.0).
        """
        if embedding is None:
            return None, 0.0
            
        try:
            df = self.load_faces()
            stored_embeddings = self.embeddings_from_df(df)
            
            if not stored_embeddings:
                return None, 0.0
            
            # Compare with all stored embeddings
            similarities = [self.cosine_similarity(embedding, emb) 
                          for emb in stored_embeddings]
            
            max_sim = max(similarities)
            if max_sim >= threshold:
                max_idx = similarities.index(max_sim)
                return df.iloc[max_idx]['Name'], max_sim
                
            return None, max_sim
            
        except Exception as e:
            print(f"Error finding match: {str(e)}")
            return None, 0.0