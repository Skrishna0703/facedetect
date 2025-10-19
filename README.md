# ArcFace Streamlit Face Recognition

A Streamlit app that uses InsightFace (ArcFace) to enroll faces and perform real-time recognition.

Features:
- Record / Enroll faces via webcam
- Real-time recognition using streamlit-webrtc
- Manage and export stored faces (stored in `faces.xlsx`)

Run:

```powershell
pip install -r requirements.txt
streamlit run app.py
```

Notes:
- If you don't have a GPU or insightface installation fails, enrollment and recognition will be disabled. The app will still run for management tasks.
- The Excel file `faces.xlsx` will be created in the app directory when you save the first face.
