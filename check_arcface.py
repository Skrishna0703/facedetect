try:
    import insightface
    import numpy as np
    
    # Initialize face analysis
    try:
        app = insightface.app.FaceAnalysis()
        app.prepare(ctx_id=0, det_size=(640, 640))
        print("✓ ArcFace model initialized successfully")
        print(f"Model directory: {insightface.utils.get_model_dir()}")
        print("\nAvailable models:")
        print(insightface.utils.list_models())
    except Exception as e:
        print(f"✗ Error initializing ArcFace model: {str(e)}")
        print("\nTrying to download model...")
        try:
            from insightface.model_zoo import get_model
            model = get_model('buffalo_l')
            print("✓ Model downloaded successfully")
        except Exception as dl_err:
            print(f"✗ Error downloading model: {str(dl_err)}")
            
except ImportError:
    print("✗ InsightFace is not installed")
    print("Please install it using:")
    print("pip install --upgrade insightface")