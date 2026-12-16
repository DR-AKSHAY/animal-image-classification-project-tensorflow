# Animal Image Classification Using ResNet50

## Project Overview

This project explores animal image classification using Deep Learning and the ResNet50 Convolutional Neural Network (CNN).

The main objective is to develop an image classification system that can identify different animal categories from photographs using a pretrained deep learning model.

The project initially uses ResNet50 with ImageNet pretrained weights to understand image classification, evaluate model predictions, and explore the limitations of pretrained models.

The next stage focuses on Transfer Learning to build a custom animal classification model.

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- ResNet50
- Deep Learning
- VS Code
- Git and GitHub

## Current Project Features

- Loading the pretrained ResNet50 model.
- Processing animal images.
- Predicting animal categories.
- Displaying Top-10 classification predictions.
- Showing prediction confidence scores.
- Exploring classification errors and model limitations.

## Project Structure

```text
fine_tuning/
│
├── animal_photos/
│   ├── animal.jpg
│   ├── dog.jpg
│   ├── fox ice.jpg
│   ├── goat.jpg
│   ├── pandu.jpg
│   └── white tiger.jpg
│
├── finetunig.py
├── .gitignore
└── README.md
```

## Model Information

**Model:** ResNet50

**Pretrained Weights:** ImageNet

**Architecture:** Convolutional Neural Network (CNN)

ResNet50 is a deep learning architecture that uses residual connections to learn visual features from images.

## Experiments and Observations

The pretrained ResNet50 model was tested on nine animal images.

The experiment demonstrated that the model can recognize several animal categories correctly but may struggle with visually similar animals or categories that are not included in its original ImageNet classification classes.

These observations help identify the limitations of using a pretrained classification model without customization.

## Future Improvements

- Prepare a custom animal image dataset.
- Apply Transfer Learning using ResNet50.
- Add a custom classification layer.
- Train the model on selected animal categories.
- Evaluate performance using accuracy, precision, recall and F1-score.
- Develop a web application for image-based animal classification.

## Learning Objectives

- Understand Deep Learning and CNN architectures.
- Learn how pretrained models work.
- Explore image classification using TensorFlow and Keras.
- Understand Transfer Learning.
- Gain practical experience in model evaluation and development.

## Author

AVINASH TRIPATHI 'MCA Student' | Artificial Intelligence and Machine Learning

## Project Status

Currently in development. The pretrained ResNet50 testing stage is complete. Custom model training and further improvements are planned.