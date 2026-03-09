import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from src.load_model_utils import extract_model, load_pretrained_model
from src.preprocess import load_and_preprocess

# 1. Configuration
TAR_PATH = "models/landmark_recognition_model.tar.gz"
DATA_DIR = "./data"
OUTPUT_DIR = "./results"

# 2. Manual Label Map for your Test Images
# (In a full app, you'd load a CSV, but for an MVP submission, this is more robust)
LABEL_MAP = {
    70154: "Taj Mahal",
    44821: "Tokyo Tower",
    # Add others as needed
}

def annotate_image(image_path, landmark_id, confidence):
    """Draws a box and label on the image and saves it."""
    name = LABEL_MAP.get(landmark_id, f"ID: {landmark_id}")
    
    # Read image
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w, _ = img.shape
    
    # Draw "Landmark Box" (Green frame)
    cv2.rectangle(img_rgb, (20, 20), (w-20, h-20), (0, 255, 0), 12)
    
    # Add Text Label
    label = f"{name} ({confidence:.1%})"
    cv2.putText(img_rgb, label, (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 6)

    # Save to /results
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, os.path.basename(image_path))
    plt.figure(figsize=(10, 10))
    plt.imshow(img_rgb)
    plt.axis('off')
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
    return out_path

def main():
    # Load Model
    model_dir = extract_model(TAR_PATH)
    model = load_pretrained_model(model_dir)

    # Get Images
    img_files = [f for f in os.listdir(DATA_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    img_paths = [os.path.join(DATA_DIR, f) for f in img_files]
    
    # Preprocess & Predict
    X = load_and_preprocess(img_paths)
    raw_preds = model.predict(X)
    
    # Handle Dictionary Output
    predictions = raw_preds[list(raw_preds.keys())[0]] if isinstance(raw_preds, dict) else raw_preds

    print("\n--- Generating Visual Results ---")
    for i, path in enumerate(img_paths):
        landmark_id = np.argmax(predictions[i])
        confidence = np.max(predictions[i])
        
        # Create visual output
        saved_at = annotate_image(path, landmark_id, confidence)
        print(f"✅ Processed {os.path.basename(path)} -> Saved to {saved_at}")

if __name__ == "__main__":
    main()