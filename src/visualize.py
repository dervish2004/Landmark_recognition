import cv2
import matplotlib.pyplot as plt
import os

def draw_label(image_path, label_text, confidence, output_folder="results"):
    # 1. Load the image
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # Convert for Matplotlib
    
    h, w, _ = img.shape
    
    # 2. Draw a simulated "Bounding Box" around the whole image 
    # (Since this is a classifier, the whole image is the landmark)
    color = (0, 255, 0) # Green
    cv2.rectangle(img, (10, 10), (w-10, h-10), color, 10)
    
    # 3. Add Text Label
    label = f"{label_text}: {confidence:.2%}"
    cv2.putText(img, label, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 5)
    
    # 4. Save and Show
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        
    output_path = os.path.join(output_folder, os.path.basename(image_path))
    plt.figure(figsize=(10,10))
    plt.imshow(img)
    plt.axis('off')
    plt.title(f"Prediction: {label}")
    plt.savefig(output_path)
    print(f"✅ Visual result saved to: {output_path}")
    
    return output_path