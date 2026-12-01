# 🌿 Plant Disease Detection Using Transfer Learning

\<p align="center">   \*\*An AI-powered deep learning application for automated plant disease identification using leaf images.\*\* \</p>

\<p align="center">   ![Python]\([https://img.shields.io/badge/Python-3.11-blue?logo=python](https://img.shields.io/badge/Python-3.11-blue?logo=python))   ![TensorFlow]\([https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow))   ![Streamlit]\([https://img.shields.io/badge/Streamlit-Web%20App-red?logo=streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red?logo=streamlit))   ![Docker]\([https://img.shields.io/badge/Docker-Containerization-blue?logo=docker](https://img.shields.io/badge/Docker-Containerization-blue?logo=docker))   ![Deep Learning]\([https://img.shields.io/badge/AI-Transfer%20Learning-purple](https://img.shields.io/badge/AI-Transfer%20Learning-purple)) \</p>

---

## 📌 Project Overview

Plant diseases significantly affect agricultural productivity, crop quality, and food security. Identifying diseases at an early stage is essential for effective crop management and minimizing agricultural losses.

This project presents a **CNN-based Plant Disease Detection System using Transfer Learning** that automatically identifies plant diseases from leaf images.

The system leverages a pre-trained deep learning model to extract meaningful visual features from plant leaves and classify them into corresponding disease categories.

Users can upload a leaf image through an interactive web interface and receive a predicted disease category along with a confidence score.

The trained model is saved in Keras format and integrated into a Streamlit application. Docker is intended to provide a consistent and portable environment for running the application.

### 🎯 Key Objective

To develop an accessible AI-based solution that simplifies preliminary plant disease identification through image classification and deep learning.

---

## ✨ Key Features

- **Automated Disease Detection:** Identifies plant disease categories directly from uploaded leaf images.
- **Transfer Learning:** Utilizes a pre-trained CNN architecture for effective visual feature extraction.
- **Image Preprocessing:** Resizes and prepares input images to match the model's expected input format.
- **Multi-Class Classification:** Supports prediction across 38 categories covering 14 plant species, as configured for the existing model.
- **Confidence-Based Prediction:** Displays the model's prediction confidence.
- **Interactive Web Interface:** Provides a user-friendly image upload and prediction experience through Streamlit.
- **Model Persistence:** Stores the trained model in `.keras` format for reuse without retraining.
- **Containerization:** Includes Docker as the planned deployment approach for portability and environment consistency.

---

## 🧠 Model Architecture and Workflow

The system follows a deep learning-based image classification pipeline.

### Architecture Workflow

```text
             INPUT
               |
               v
       Plant Leaf Image
               |
               v
       Image Preprocessing
      (Resize / Normalize)
               |
               v
       Pre-trained CNN
      Feature Extraction
               |
               v
       Classification Layers
               |
               v
       Multi-Class Prediction
               |
               v
       Predicted Disease
        + Confidence Score
               |
               v
             OUTPUT
```

### 1. Image Acquisition

The user uploads an image of a plant leaf through the Streamlit application.

Supported image formats include:

- JPG
- JPEG
- PNG

### 2. Image Preprocessing

The uploaded image is prepared before model inference.

Preprocessing involves:

- Loading the image.
- Converting it into the required color format.
- Resizing it to the model's expected dimensions.
- Normalizing pixel values according to the model's training pipeline.
- Converting the processed image into a numerical tensor.

### 3. Transfer Learning

Transfer learning enables the reuse of knowledge learned by a pre-trained deep learning model.

Instead of learning all visual features from scratch, the model utilizes previously learned representations such as:

- Edges and boundaries.
- Textures and patterns.
- Leaf structures.
- Disease-related visual characteristics.

These extracted features are used by the classification layers to identify the corresponding plant disease category.

### 4. Disease Classification

The processed image is passed to the trained CNN model.

The model generates class scores, which are used to determine the most likely disease category.

### 5. Prediction Output

The application presents:

- Predicted disease category.
- Model confidence score.
- Uploaded leaf image.

---

## 🛠️ Technology Stack

| Technology         | Purpose                                     |
| ------------------ | ------------------------------------------- |
| Python             | Core programming language                   |
| TensorFlow / Keras | Deep learning and model inference           |
| CNN                | Image feature extraction and classification |
| Transfer Learning  | Reusing pre-trained visual representations  |
| NumPy              | Numerical computations                      |
| Pillow (PIL)       | Image processing                            |
| Streamlit          | Interactive web application                 |
| Docker             | Containerization and portability            |
| Google Colab       | Cloud-based model development and testing   |

---

## 📂 Project Structure

```text
plant-disease-detection/
│
├── app.py
│
├── plant_disease_model.keras
│
├── class_names.json
│
├── requirements.txt
│
├── Dockerfile
│
├── README.md
│
├── assets/
│   ├── project-banner.png
│   ├── application-home.png
│   ├── image-upload.png
│   └── prediction-result.png
│
└── venv/
```

*Note: The assets folder and Dockerfile should be created as part of project documentation and containerization. The virtual environment should not be uploaded to GitHub.*

---

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.11
- pip
- Visual Studio Code (recommended)
- Git
- Docker Desktop (for containerized execution)

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/plant-disease-detection.git
```

Navigate into the project directory:

```bash
cd plant-disease-detection
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Run the Application

```bash
python -m streamlit run app.py
```

The application will be accessible through the local Streamlit URL displayed in the terminal, typically:

```text
http://localhost:8501
```

---

## 🚀 Application Workflow

1. Launch the Plant Disease Detection application.
2. Upload a plant leaf image.
3. The application reads and preprocesses the uploaded image.
4. The trained CNN model processes the image.
5. The model predicts the corresponding disease category.
6. The application displays the prediction and confidence score.

---

## 🐳 Docker Containerization

Docker is intended to package the application and its dependencies into a consistent execution environment.

### Benefits of Dockerization

- Consistent runtime environment.
- Reduced dependency conflicts.
- Application portability.
- Simplified deployment across supported systems.
- Easier application maintenance and scaling.

### Build Docker Image

After configuring the Dockerfile:

```bash
docker build -t plant-disease-detection .
```

### Run the Container

```bash
docker run -p 8501:8501 plant-disease-detection
```

Open:

```text
http://localhost:8501
```

---

## 📊 Model Performance

The project resume reports a classification accuracy of **98.36%**.

The reported result should be accompanied by the corresponding evaluation evidence, including the dataset split, evaluation procedure, and test metrics.

Relevant evaluation metrics include:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

*Note: The 98.36% figure is a reported project result and should be retained as a verified test result only when supported by the model's evaluation records.*

---

## 🔮 Future Enhancements

- Expand disease recognition to additional crop varieties.
- Improve robustness against varying lighting conditions and complex backgrounds.
- Integrate real-time leaf image detection through mobile cameras.
- Provide disease-specific agricultural management recommendations.
- Develop a mobile-friendly application.
- Deploy the application through a cloud hosting platform.
- Integrate multilingual support for improved accessibility.

---

## ⚠️ Disclaimer

This application is intended for preliminary plant disease identification and educational purposes.

Predictions are generated using patterns learned from the model's training dataset. The model may misclassify unfamiliar plant species, unsupported conditions, or real-world images that differ from its training data.

A high confidence score does not guarantee a correct diagnosis. The application should not replace professional agricultural assessment.

---

## 👩‍💻 Author

**Asritha Gunturu**

B.Tech – Computer Science and Engineering
Specialization: Artificial Intelligence and Machine Learning

- GitHub: [https://github.com/YOUR_USERNAME](https://github.com/YOUR_USERNAME)
- LinkedIn: [https://www.linkedin.com/in/YOUR_PROFILE/](https://www.linkedin.com/in/YOUR_PROFILE/)

---

\<p align="center">
&#x20; \*\*Building intelligent solutions for smarter and more sustainable agriculture. 🌱\*\*
\</p>
