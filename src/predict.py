import numpy as np

def make_prediction(model, preprocessed_images):
    """
    Takes a batch of images and returns the top Landmark IDs and confidence scores.
    """
    # Run the model
    raw_preds = model.predict(preprocessed_images)
    
    # Keras 3 TFSMLayer returns a dictionary, we need the actual tensor
    if isinstance(raw_preds, dict):
        key = list(raw_preds.keys())[0]
        predictions = raw_preds[key]
    else:
        predictions = raw_preds
        
    results = []
    for pred in predictions:
        landmark_id = np.argmax(pred)
        confidence = np.max(pred)
        results.append({
            "landmark_id": int(landmark_id),
            "confidence": float(confidence)
        })
        
    return results