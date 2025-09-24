# Country Border Recognition Project
[![View Demo](https://img.shields.io/badge/Demo-GitHub%20Pages-blue)](https://jkorzekwa55.github.io/country-border-model/)

This project combines **deep learning** and a **web application** to recognize country borders drawn by users.  
A model trained on custom sketch datasets predicts which country the user drew, and a React-based web app allows them to provide feedback.

---

## 📊 Dataset

The dataset was created manually and includes:

- **Real sketches** of country borders.  
- **Augmented sketches** (rotation, scaling, noise, etc.) to improve generalization.  
    - This augemnted skecthes were 
- **Validation set** containing:
  - Real sketches.
  - Real borders generated from **GeoJSON** files.  
    - These GeoJSON files were obtained from [GeoBoundaries](https://www.geoboundaries.org).  
    - A preprocessing script, [`transform_geojson.py`](./transform_geojson.py), was used to transform them into usable sketches.

Dataset is organized as:
```
/dataset
│── train/  # Training images
│── val/    # Validation images
```

---

## 🧠 Model

- Base model: [`YOLOv8n-cls`](https://docs.ultralytics.com/tasks/classification/) (classification model).  
- Framework: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics).  
- Training performed on the custom dataset with 50 countries as target classes.  
- Training outputs (weights, metrics, logs) are stored in: /runs/classify/train11/
- Main training and tuning experiments are documented in:  
  - [`boundaries_model.ipynb`](./boundaries_model.ipynb)

The current model supports **50 countries**, but the long-term goal is to scale to **all countries worldwide**.

---

## Project Structure

```
country-border-model/
│── boundaries_model.ipynb  # Notebook for training and tuning
│── transform_geojson.py    # Script to generate validation data from GeoJSON
│── transform_images.py     # Script to generate training data from /images folder with sketches
│── dataset/                # Custom dataset (train + validation)
│── runs/classify/train11/  # Model training outputs (weights, logs, metrics)
│── country-draw/           # React app for user interaction
│── README.md               # This file
```

---

## Goals

- ✅ Train a model capable of recognizing at least **50 country borders** from sketches.  
- ✅ Build a **web app** where users can:
  - Draw a border on a canvas.  
  - Get predictions from the trained model.  
  - Provide feedback if the prediction is incorrect.  

- 🔜 Expand model coverage to **all countries worldwide**.  
- 🔜 Continuously improve the dataset and model through user feedback.  

---

## Web Application

The React app (located in [`country-draw/`](./country-draw)) provides the interface for end users:

- Users draw borders on a canvas.  
- The trained YOLO model (converted for TensorFlow.js) predicts which country it is.  
- Users can submit feedback, which is stored in **Supabase** for further model improvements.

---

## References

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)  
- [GeoBoundaries](https://www.geoboundaries.org) – source of real country borders  

