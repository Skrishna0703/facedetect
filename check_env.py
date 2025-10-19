import importlib.util
mods = ['streamlit','cv2','insightface','openpyxl','PIL']
for m in mods:
    spec = importlib.util.find_spec(m)
    print(f"{m}: {spec is not None}")
