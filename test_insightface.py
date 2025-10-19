try:
    import insightface
    print("✓ InsightFace imported successfully")
    print(f"InsightFace version: {insightface.__version__}")
    
    from insightface.app import FaceAnalysis
    print("✓ FaceAnalysis imported successfully")
    
    app = FaceAnalysis(name='buffalo_l')
    print("✓ FaceAnalysis instance created")
    
    app.prepare(ctx_id=0, det_size=(640, 640))
    print("✓ Model prepared successfully")
    
    print("\nModel directory:", insightface.utils.get_model_dir())
    print("\nAvailable models:")
    print(insightface.utils.list_models())
    
except ImportError as e:
    print(f"✗ Import Error: {str(e)}")
except Exception as e:
    print(f"✗ Error: {str(e)}")