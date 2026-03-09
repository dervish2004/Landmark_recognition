import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array

def load_and_preprocess(image_paths, target_size=(321, 321)):
    """Resizes and normalizes images for the Asia model."""
    processed_images = []
    for img_path in image_paths:
        try:
            # Resize to exactly 321x321
            img = load_img(img_path, target_size=target_size)
            img_array = img_to_array(img) / 255.0
            processed_images.append(img_array)
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            
    return np.array(processed_images)