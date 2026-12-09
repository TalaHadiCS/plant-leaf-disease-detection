
# Plant Leaf Disease Detection Using Image Segmentation and KNN Classification

## 1. Project Overview

This computer vision project focuses on detecting and classifying tomato leaf diseases using digital image processing and machine learning techniques in MATLAB.

The system applies image preprocessing, HSV-based image segmentation, feature extraction, and K-Nearest Neighbors (KNN) classification to identify healthy and diseased tomato leaves.

## 2. Project Objectives

- Detect and segment tomato leaves from image backgrounds.
- Extract color, texture, and shape features.
- Classify tomato leaves into three categories.
- Evaluate segmentation performance using Intersection over Union (IoU).
- Compare different KNN classification models.
- Optimize KNN performance through hyperparameter tuning.
- Visualize classification and segmentation results.

## 3. Dataset

The project uses a subset of the PlantVillage Dataset containing 4,500 tomato leaf images.

| Class | Number of Images |
|---|---:|
| Tomato Early Blight | 1,000 |
| Tomato Late Blight | 1,909 |
| Tomato Healthy | 1,591 |
| Total | 4,500 |

The original dataset was divided into:

- Training images: 3,600 (80%)
- Testing images: 900 (20%)

The optimized model uses 10,800 training samples after data augmentation.

Dataset source:

[PlantVillage Dataset - Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease)

The dataset listing specifies an unknown license. Redistribution permissions have not been verified. All rights remain with their respective owners.

## 4. Project Methodology

The system follows these main processing stages:

1. Image acquisition
2. Image preprocessing
3. HSV color space conversion
4. Image segmentation
5. Binary mask generation
6. Leaf boundary detection
7. Feature extraction
8. Feature normalization
9. KNN classification
10. Performance evaluation and visualization

## 5. Feature Extraction

The project investigates three main categories of image features:

### Color Features

- Mean Red
- Mean Green
- Mean Blue

### Texture Features

- Contrast
- Energy
- Homogeneity

### Shape Features

- Area
- Perimeter

Different feature configurations were evaluated across the classification models.

## 6. Classification Model Comparison

Four KNN model configurations were evaluated.

| Model | Test Accuracy |
|---|---:|
| KNN Without Segmentation | 86.89% |
| KNN with HSV Segmentation | 84.56% |
| Enhanced KNN | 80.89% |
| Optimized KNN | 83.67% |

![Model Comparison](Results/Optimized_Model_Comparison.png)

The baseline model achieved the highest overall classification accuracy. However, the optimized model improved performance compared with the enhanced KNN model while incorporating segmentation and hyperparameter optimization.

## 7. KNN Hyperparameter Optimization

Multiple values of K were evaluated using cross-validation.

- Tested K values: 1, 3, 5, 7, 9, 11, and 15
- Best K: 15
- Training samples: 10,800
- Testing images: 900
- Correct predictions: 753
- Incorrect predictions: 147
- Test accuracy: 83.67%

![KNN Optimization](Results/Optimized_K_Selection.png)

## 8. Optimized Model Performance

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 83.67% |
| Macro Precision | 82.04% |
| Macro Recall | 81.56% |
| Macro F1-score | 81.68% |

### Class-Level Performance

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Early Blight | 73.33% | 65.67% | 69.29% |
| Late Blight | 83.25% | 82.15% | 82.70% |
| Healthy | 89.54% | 96.86% | 93.05% |

### Confusion Matrix

![Optimized Confusion Matrix](Results/Optimized_Confusion_Matrix.png)

### Performance Metrics

![Performance Metrics](Results/Optimized_Performance_Metrics.png)

## 9. Segmentation Evaluation

Segmentation performance was evaluated using Intersection over Union (IoU) on 15 selected images, with five images from each class.

| Class | Mean IoU |
|---|---:|
| Early Blight | 74.80% |
| Late Blight | 68.26% |
| Healthy | 91.88% |
| Overall Mean IoU | 78.31% |

- Minimum IoU: 19.62%
- Maximum IoU: 96.72%

![IoU Results](Results/IoU_All_Images.png)

![Mean IoU by Class](Results/IoU_Class_Comparison.png)

## 10. Image Segmentation Results

### Healthy Leaf Segmentation

![Healthy Leaf Segmentation](Results/Segmentation_Results.png)

### Diseased Leaf Segmentation

![Diseased Leaf Segmentation](Results/Diseased_Segmentation_Results.png)

## 11. Final Disease Detection

The final visualization demonstrates:

- Original image
- Preprocessed image
- HSV segmentation mask
- Segmented leaf
- Detected leaf boundary
- Actual and predicted classes
- KNN vote score
- Classification result

The KNN vote score represents agreement among neighboring samples and should not be interpreted as a calibrated probability.

## 12. Multiple Image Classification

The optimized KNN model was demonstrated using 15 test images.

- Correct classifications: 13
- Incorrect classifications: 2
- Sample accuracy: 86.67%
- Full test accuracy: 83.67%

![Multiple Image Classification](Results/Optimized_Multiple_Images_Classification.png)

## 13. Project Structure

    plant-leaf-disease-detection/
    |
    |-- Classification_Dataset/
    |-- Documentation/
    |-- Ground_Truth_Masks/
    |-- Images/
    |-- MATLAB_Code/
    |-- Models/
    |-- Results/
    |-- README.md

Folder descriptions:

- Classification_Dataset: Tomato leaf dataset required for training and testing.
- Documentation: Project report and presentation.
- Ground_Truth_Masks: Reference masks used for segmentation evaluation.
- Images: Sample leaf images.
- MATLAB_Code: MATLAB implementation files.
- Models: Saved KNN classification models.
- Results: Generated figures and evaluation results.

## 14. Software Requirements

- MATLAB
- Image Processing Toolbox
- Statistics and Machine Learning Toolbox

The project was tested using MATLAB R2026b.

## 15. How to Run the Project

Clone or download the repository.

Open MATLAB and navigate to the MATLAB_Code folder.

Ensure that the Classification_Dataset folder is available in the project root with the following class folders:

    Classification_Dataset/
    |-- Tomato_Early_blight/
    |-- Tomato_Late_blight/
    |-- Tomato_healthy/

### Image Segmentation and Feature Extraction

Run the following scripts in order:

1. Image_Segmentation.m
2. Diseased_Leaf_Segmentation.m
3. Feature_Extraction.m

### Model Training and Classification

Run the following scripts in order:

1. Disease_Classification.m
2. Integrated_Disease_Detection.m
3. Final_Disease_Detection.m
4. Optimized_Disease_Detection.m

### Final Visualization and Testing

1. Final_Visualization.m
2. Test_Multiple_Images.m

### Segmentation Performance Evaluation

1. Select_IoU_Images.m
2. Create_Ground_Truth_Masks.m
3. IoU_Evaluation.m
4. Mean_IoU_Evaluation.m

The generated results and trained models are stored in the Results and Models folders.

## 16. Limitations

- The system focuses on three tomato leaf categories.
- Segmentation performance may be affected by complex backgrounds, shadows, and severe leaf damage.
- Early blight and late blight may have similar visual characteristics, resulting in misclassification.
- The optimized model does not outperform the baseline model in overall test accuracy.
- Performance on images collected under different real-world conditions has not been established.

## 17. Future Work

- Extend the system to additional plant species and diseases.
- Investigate deep learning models such as CNNs.
- Improve segmentation under challenging lighting conditions.
- Develop real-time disease detection.
- Deploy the system as a web or mobile application.

## 18. Project Documentation

- Final Project Report
- Project Presentation

Project documentation is organized in the Documentation folder.

## 19. Acknowledgments

The PlantVillage Dataset was used for image processing, model training, and performance evaluation.

This project was developed for academic and educational purposes as part of a Computer Vision course.

---

## Web Application – Plant Health AI

As an additional project enhancement, an interactive web application was developed using Python, Streamlit, and MATLAB Engine API.

The application allows users to upload tomato leaf images, perform image processing, and detect plant diseases using the trained Optimized KNN model.

### Web Application Features

- Interactive and user-friendly interface.
- Image upload supporting JPG, JPEG, and PNG formats.
- Automatic image preprocessing.
- HSV-based image segmentation.
- Color, texture, and shape feature extraction.
- Optimized KNN disease classification.
- Visualization of leaf boundaries.
- Display of classification results and KNN vote scores.
- Downloadable analysis report and processed images in ZIP format.
- Color-coded classification results.

### Supported Classes

| Class | Description |
|---|---|
| Healthy | Healthy tomato leaf |
| Early Blight | Tomato leaf affected by Early Blight |
| Late Blight | Tomato leaf affected by Late Blight |

### Model Performance

| Metric | Value |
|---|---|
| Dataset Images | 4,500 |
| Training Images Before Augmentation | 3,600 |
| Testing Images | 900 |
| Optimized K | 15 |
| Model Test Accuracy | 83.67% |
| Supported Classes | 3 |

### Technologies Used

- Python 3.14.7
- Streamlit 1.68.0
- MATLAB R2026b
- MATLAB Engine API for Python
- Pillow
- Image Processing Toolbox
- Statistics and Machine Learning Toolbox

### System Workflow

1. Upload a tomato leaf image.
2. Resize and preprocess the image.
3. Apply HSV segmentation.
4. Extract color, texture, and shape features.
5. Normalize the extracted features.
6. Classify the image using Optimized KNN.
7. Display classification results and processing stages.
8. Download the analysis report.

### Web Application Screenshots

#### 1. Home Page

![Home Page](Web_Application/Screenshots/Home_Page.png)

The main interface displays project information, model performance, supported disease classes, and the image upload section.

#### 2. Healthy Leaf Classification

![Healthy Result](Web_Application/Screenshots/Healthy_Result.png)

![Healthy Pipeline](Web_Application/Screenshots/Healthy_Pipeline.png)

The model predicted a healthy tomato leaf with a KNN vote score of 100%.

#### 3. Early Blight Classification

![Early Blight Result](Web_Application/Screenshots/Early_Blight_Result.png)

![Early Blight Pipeline](Web_Application/Screenshots/Early_Blight_Pipeline.png)

The model predicted Early Blight with a KNN vote score of 100%.

#### 4. Late Blight Classification

![Late Blight Result](Web_Application/Screenshots/Late_Blight_Result.png)

![Late Blight Pipeline](Web_Application/Screenshots/Late_Blight_Pipeline.png)

The model predicted Late Blight with a KNN vote score of 80%.

#### 5. Download Analysis Report

![Download Report](Web_Application/Screenshots/Download_Report.png)

The application allows users to download a ZIP archive containing:

- Analysis_Report.txt
- original.png
- preprocessed.png
- mask.png
- segmented.png
- boundary.png

### How to Run the Web Application

#### Prerequisites

- Python 3.14.7
- MATLAB R2026b
- Image Processing Toolbox
- Statistics and Machine Learning Toolbox
- MATLAB Engine API for Python
- Trained Optimized KNN model

#### Step 1: Clone the Repository

```bash
git clone https://github.com/TalaHadiCS/plant-leaf-disease-detection.git
cd plant-leaf-disease-detection
```

#### Step 2: Install Required Libraries

```bash
python -m pip install -r Web_Application/requirements.txt
```

#### Step 3: Run the Application

```bash
python -m streamlit run Web_Application/app.py
```

#### Step 4: Open the Application

Open the following address in your browser:

http://localhost:8501

Upload a tomato leaf image and click **Analyze Leaf** to start the classification process.

### Web Application Files

- `Web_Application/app.py`: Streamlit web interface.
- `Web_Application/requirements.txt`: Required Python libraries.
- `Web_Application/Screenshots/`: Web application screenshots.
- `MATLAB_Code/Web_Disease_Detection.m`: MATLAB image processing and classification function.
- `Models/Optimized_KNN_Model.mat`: Trained Optimized KNN model.

### Limitations

- The application currently supports three tomato leaf classes.
- HSV segmentation may exclude severely damaged or discolored leaf regions.
- Predictions may be less reliable for images outside the training dataset.
- KNN vote scores are not guaranteed probabilities of disease.
- The application currently runs locally and requires MATLAB.

### Additional Project Contributions

The project includes the following additional enhancements:

- Public GitHub repository with source code and documentation.
- Interactive web application integrating Python and MATLAB.
- Visual image processing pipeline.
- Downloadable classification reports and processed images.

These enhancements improve the usability, accessibility, reproducibility, and practical demonstration of the proposed computer vision system.

---
