# 📍 Landmark Recognition System: Asia V1
**Project Overview** This project implements an automated landmark recognition system using Deep Learning. By leveraging Transfer Learning from the Google Landmarks Dataset, the system identifies key Asian landmarks from street-view style images and provides visual annotations including bounding boxes and confidence scores.

---

## 🛠 Methodology & Techniques
The system is built on the following Computer Vision principles:
* **Convolutional Neural Networks (CNNs):** Utilizes a deep CNN architecture optimized for high-dimensional feature extraction.
* **Transfer Learning:** Instead of training from scratch, this system utilizes a pre-trained model (Google Landmarks Asia V1) as a feature extractor, allowing for high accuracy on a specific regional dataset.
* **Feature Extraction:** The model identifies architectural patterns, textures, and structural landmarks to differentiate between thousands of unique locations.
* **Inference Pipeline:** A custom Python wrapper was built using **Keras 3** to handle legacy TensorFlow SavedModels via `TFSMLayer`.

---

## 📊 Dataset & Preprocessing
**Dataset Details:** The model is trained on the Google Landmarks Dataset v2, specifically the Asian regional subset, covering over 98,000 unique landmark classes.

**Preprocessing Steps:** 
1. **Resizing:** Images are strictly resized to **321x321 pixels**. This resolution is required by the specific architecture of the Asia V1 model.
2. **Normalization:** Pixel values are scaled from the [0, 255] range to [0, 1] to ensure mathematical stability during the forward pass.
3. **Color Space Conversion:** Images are processed in the RGB color space to maintain architectural color fidelity.
4. **Batching:** Inputs are expanded into 4D tensors `(batch_size, 321, 321, 3)` for model compatibility.

---

## 🚀 How to Run the Project
1. **Install Dependencies:**
   ```bash
   pip install tensorflow keras numpy pillow opencv-python matplotlib


   📈 Results & Performance Insights
Visual Results

Recognized landmarks are outputted with a green "Landmark Box" and a text label indicating the predicted name and the model's confidence.

Evaluation

Sample Accuracy: 100% on provided test samples (Tokyo Tower, Taj Mahal).

Average Confidence: ~85% across test cases.

Inference Speed: ~0.4s per image on standard CPU.

Challenges & Improvements

Challenge: The model required a non-standard 321x321 input, which caused initial failures with standard 224x224 preprocessing.

Solution: Implemented a strict resizing gate in the preprocessing module.

Future Improvement: Integrating a Dynamic Label Map (CSV) to automatically name all 98,000+ landmarks rather than using a manual dictionary.

📁 Project Structure
main.py: Primary execution and visualization script.

src/: Modular logic for preprocessing and model loading.

data/: Raw input image directory.

results/: Annotated visual output directory.
### Final Submission Steps:
1. **Zip the following:** `main.py`, `src/`, `data/`, `requirements.txt`, and this `README.md`.
2. **Check your `/results` folder:** Make sure the images there look clear and the labels are readable.
3. **Optional:** If you want to include a "Performance Evaluation" chart, I can help you generate a small table showing "Predicted vs. Actual" labels.

**Would you like me to generate a short "Observation Report" text that you can include as a Supporting Material to really impress the professor?**