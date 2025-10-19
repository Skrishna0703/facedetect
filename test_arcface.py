import os
import insightface
import numpy as np

print("1. Testing InsightFace import...")
print(f"InsightFace version: {insightface.__version__}")

print("\n2. Creating FaceAnalysis instance...")
app = insightface.app.FaceAnalysis()

print("\n3. Model directory:")
model_dir = insightface.utils.get_model_dir()
print(f"Model directory: {model_dir}")
os.makedirs(model_dir, exist_ok=True)

print("\n4. Preparing model...")
app.prepare(ctx_id=0, det_size=(640, 640))

print("\n5. Available models:")
print(insightface.utils.list_models())