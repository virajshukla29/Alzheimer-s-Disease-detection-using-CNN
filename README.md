# Alzheimer’s Disease Detection using CNN

A Python application for detecting stages of Alzheimer’s disease from medical images using a custom Convolutional Neural Network (CNN). The project includes data preprocessing, augmentation, class balancing with SMOTE, model training, and evaluation.

## Project Overview

This implementation uses TensorFlow and Keras to build and train a CNN model for multi-class classification of Alzheimer’s disease stages. The workflow includes:

- Loading image data from a structured dataset directory
- Applying preprocessing and data augmentation
- Balancing classes using SMOTE
- Training a custom CNN architecture
- Saving the best model to `alzheimer_model.h5`
- Plotting training / validation accuracy and loss

## Repository Structure

- `app.py` - main training script for model building, preprocessing, augmentation, and training
- `alzheimers-detection.ipynb`, `alzheimers-detection copy.ipynb`, `classifier.ipynb`, `improved_model.ipynb`, `model.ipynb` - supporting notebooks for experimentation and model analysis
- `README.md` - project documentation
- `AlzheimerDataset/` - expected dataset directory with `train/` and `test/` subfolders
- `dataset/` - working directory created at runtime by `app.py`

## Requirements

Recommended Python packages:

- Python 3.8+ or compatible
- tensorflow
- keras
- numpy
- pandas
- scikit-learn
- imbalanced-learn
- matplotlib

Install requirements with pip:

```bash
pip install tensorflow keras numpy pandas scikit-learn imbalanced-learn matplotlib
```

## Dataset Structure

Place your image dataset under `AlzheimerDataset/` with the following layout:

```
AlzheimerDataset/
  train/
    class1/
    class2/
    class3/
    class4/
  test/
    class1/
    class2/
    class3/
    class4/
```

The script expects folder names to represent labels, and it automatically copies data into `dataset/` for training.

## Running the Application

Run the main script from the project root:

```bash
python app.py
```

The script will:

1. Create a `dataset/` directory and copy training/test images into it
2. Detect available TPU or fallback to default strategy
3. Build and compile a CNN model
4. Apply augmentation and oversampling (SMOTE)
5. Train the model with early stopping and checkpoint saving
6. Save the best model as `alzheimer_model.h5`
7. Display training and validation accuracy/loss plots

## Notes

- `app.py` currently uses `image_dataset_from_directory` and expects labels inferred from directory names.
- Ensure the dataset contains enough examples per class for effective training.
- Modify `IMG_SIZE`, batch size, epochs, and model architecture as needed for experimentation.

## License

This repository is provided for educational and research purposes.
