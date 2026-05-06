# 📍 Landmark Recognition System: Asia V1

## 📌 Project Overview

This project is a **deep learning-based landmark recognition system** designed to identify famous Asian landmarks from images. It leverages **transfer learning on the Google Landmarks Dataset v2 (Asian subset)** to classify over **98,000 landmark categories**.

The system performs:

* Landmark classification from input images
* Confidence scoring for predictions
* Visual annotation with predicted labels

It is optimized for **street-view and real-world images**, making it suitable for travel, geo-tagging, and AI-based image understanding applications.

---

## ⚙️ Technologies Used

* Python 3.10+
* TensorFlow / Keras 3
* TFSMLayer (SavedModel compatibility layer)
* NumPy
* OpenCV
* Pillow (PIL)
* Matplotlib
* Google Landmarks Dataset v2

---

## 🧠 Approach / How It Works

### 1. 🧩 Model Architecture

* Uses a **pre-trained CNN-based landmark recognition model**
* Built using **transfer learning** on Google Landmarks Dataset
* Acts as a **feature extractor for architectural and visual patterns**

---

### 2. 🖼️ Input Processing Pipeline

Each input image goes through a strict preprocessing pipeline:

* Resize → 321 × 321 pixels (model-specific requirement)
* Normalize → pixel values scaled to [0, 1]
* Convert → RGB color space
* Expand dimensions → (1, 321, 321, 3)

---

### 3. 🔍 Prediction Pipeline

* Image is passed into the trained model
* Model outputs probability distribution across landmark classes
* Top prediction is selected with highest confidence score
* Result is mapped to a readable landmark label

---

### 4. 🏷️ Visualization

* Bounding-style annotation overlay
* Predicted landmark name
* Confidence score displayed on image
* Output saved in `/results` directory

---

## ▶️ How to Run the Project

### 1. Install Dependencies

```bash
pip install tensorflow keras numpy pillow opencv-python matplotlib
```

### 2. Run the Project

```bash
python main.py
```

### 3. Folder Setup

```
project/
│── main.py
│── src/
│   ├── model_loader.py
│   ├── preprocess.py
│   ├── inference.py
│── data/
│   ├── input_images/
│── results/
│── requirements.txt
│── README.md
```

---

## 📊 Results / Performance

* Sample Accuracy: ~100% (Taj Mahal, Tokyo Tower test cases)
* Average Confidence: ~85%
* Inference Speed: ~0.4s per image (CPU)

---

## 📸 Sample Output

* Annotated image with predicted landmark
* Confidence score displayed (e.g., "Taj Mahal – 0.92")
* Saved in `/results` folder

---

## 🚧 Challenges Faced

### ❌ Challenges

* Model required fixed input size (321×321)
* Large class space (~98,000 landmarks)
* Preprocessing mismatch with standard CNN pipelines

### ✔️ Solutions

* Implemented strict resizing pipeline
* Built TFSMLayer-based inference wrapper
* Optimized preprocessing consistency

---

## 🔮 Future Improvements

* Dynamic label mapping using CSV for all 98K classes
* Model optimization using ONNX / TensorRT
* Flask / FastAPI deployment
* Geo-tagging integration
* Evaluation metrics dashboard (confusion matrix, precision-recall)

---

## 📁 Project Structure

```
main.py → Entry point
src/ → Core ML pipeline
data/ → Input images
results/ → Output predictions
requirements.txt → Dependencies
README.md → Documentation
```

---

⭐ If you like this project, consider improving it with a web UI or deployment demo!
