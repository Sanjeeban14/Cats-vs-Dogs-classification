# Cat vs Dog Image Classification using Machine Learning and Flask

## Project Overview
This project implements a Cat vs Dog image classification system using traditional Machine Learning models and deploys it as a web application using Flask.

The system allows a user to upload an image and performs classification using the following models simultaneously:
- Support Vector Machine (SVM)
- Random Forest Classifier
- Logistic Regression
- K-Means Clustering

The prediction results and model accuracies are displayed side by side on the web interface.
![Example](image-1.png)
---

## Objectives
- To understand the complete machine learning pipeline
- To perform image preprocessing using OpenCV
- To train and compare multiple ML models
- To deploy trained models using Flask
- To build a simple frontend using HTML and CSS
- To analyze and compare model performance

---

## Technologies Used

### Programming Language
- Python 3.x

### Libraries and Frameworks
- NumPy
- OpenCV
- Scikit-learn
- Joblib
- Flask
- HTML
- CSS

---

## Project Structure
```text
cat-dog-classification/
│\
├── dataset/
│ ├── cats/
│ └── dogs/
│
├── models/
│ ├── svm.pkl
│ ├── rf.pkl
│ ├── lr.pkl
│ ├── kmeans.pkl
│ └── accuracies.json
│
├── training/
│ └── train_models.py
│
├── static/
│ └── style.css
│
├── templates/
│ └── index.html
│
├── app.py
├── requirements.txt
└── README.md

```
---

## Dataset Description
- The dataset contains images of cats and images of dogs
- Images are stored in separate folders:
  - `datasets/cats/`
  - `datasets/dogs/`
- Labels are assigned automatically based on folder names

---

## Image Preprocessing
Image preprocessing is performed using OpenCV:
- Resize all images to fixed dimensions
- Convert images to grayscale
- Flatten images into one-dimensional feature vectors
- Normalize pixel values
- Split data into training and testing sets

---

## Machine Learning Models Used

### 1. Support Vector Machine (SVM)
- Uses RBF kernel for non-linear classification
- Performs well on high-dimensional data

### 2. Random Forest Classifier
- Ensemble learning method using multiple decision trees
- Reduces overfitting and improves generalization

### 3. Logistic Regression
- Linear classification algorithm
- Used as a baseline model for comparison

### 4. K-Means Clustering
- Unsupervised learning algorithm
- Clusters images into two groups (Cat and Dog)
- Cluster labels are mapped to class labels using majority voting
- Accuracy is calculated after label mapping

---

## Model Training and Evaluation
- All models are trained using the training dataset
- Accuracy is calculated using the test dataset
- Trained models are saved using Joblib
- Accuracies are stored in `accuracies.json` and displayed on the web interface

---

## Web Application (Flask)

### Features
- Image upload functionality
- Simultaneous prediction using all four models
- Image preview retained after submission
- Side-by-side comparison of:
  - Uploaded image
  - Model prediction
  - Model accuracy

---

## How to Run the Project

### Step 1: Create Virtual Environment
```bash
python -m venv venv
```
### Step 2: Activate Virtual Environment
Windows:
```
venv\Scripts\activate
```
Linux / macOS:
```bash
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Train the Models
```bash
cd training
python train_models.py
```
### Step 5: Run Flask Application
```bash
python app.py
```
### Step 6: Open in Browser
```text
http://127.0.0.1:5000
```
---

## Results
- SVM, Random Forest, and Logistic Regression show moderate accuracy
- K-Means accuracy is lower as it is an unsupervised algorithm
- Accuracy values typically range between 50% and 75%
- Performance is limited due to the use of raw pixel features

---

## Limitations
- Traditional ML models are used instead of deep learning
- Flattened pixel features reduce spatial information
- K-Means is unsupervised and not ideal for image classification
- Performance depends on image quality and lighting

---

## Learning Outcomes
- Understanding of end-to-end ML workflow
- Hands-on experience with OpenCV and Flask
- Model comparison and evaluation
- Frontend and backend integration
- Understanding limitations of unsupervised learning for classification
---