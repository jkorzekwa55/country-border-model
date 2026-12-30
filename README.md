# Country Border Recognition Project
[![View Demo](https://img.shields.io/badge/Demo-GitHub%20Pages-blue)](https://jkorzekwa55.github.io/country-border-model/)

This project combines **deep learning** and a **web application** to recognize country borders drawn by users.  
A model trained on custom sketch datasets predicts which country the user drew, and a React-based web app allows them to provide feedback.

---

## 📊 Dataset

The dataset covers 50 countries and is built from hand drawings and real borders:

- **Training (1,990 images):** 199 original hand drawings from [`sketches/`](./sketches), plus nine altered copies of each (rotation, perspective, line thickness, blur, pencil effect).
  - Created by [`transform_images.py`](./transform_images.py).
- **Validation (85 images):** 49 separate hand drawings from [`sketches_val/`](./sketches_val) and 36 real borders from [`images/`](./images).
  - Created by [`transform_validation.py`](./transform_validation.py).
  - The real borders come from [GeoBoundaries](https://www.geoboundaries.org).

Every image is centred and rescaled to 224x224 without stretching. The app does the same to the user's drawing, in [`normalizeDrawing.ts`](./country-draw/src/utils/normalizeDrawing.ts), so the two must be kept in sync.

Both scripts stop if their output folder already exists. To rebuild the dataset, remove `dataset/train` and `dataset/val` first.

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
- Mirroring is turned off (`fliplr=0.0`), because a mirrored country is a different shape.  
- Training outputs (weights, metrics, logs) are stored in: /runs/classify/v2_no_mirror/
- Validation accuracy: 95% first guess (81 of 85) and 98% top 5. In the app, the converted model gets 93% (79 of 85).  
- Main training and tuning experiments are documented in:  
  - [`boundaries_model.ipynb`](./boundaries_model.ipynb)

The current model supports **50 countries**, but the long-term goal is to scale to **all countries worldwide**.

---

## Project Structure

```
country-border-model/
│── boundaries_model.ipynb  # Notebook for training and tuning
│── transform_images.py     # Script to generate training data from the drawings in /sketches
│── transform_validation.py # Script to generate validation data from /sketches_val and /images
│── sketches/               # Original hand drawings for training
│── sketches_val/           # Original hand drawings for validation
│── images/                 # Real country borders from GeoBoundaries
│── dataset/                # Custom dataset (train + validation)
│── runs/classify/v2_no_mirror/  # Outputs of the model used by the app
│── runs/classify/train11/  # Outputs of the previous model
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

