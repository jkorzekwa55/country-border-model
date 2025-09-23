"""
transform_images.py

This script generates augmented training data from existing border sketches
placed in the `/images` folder. 

Steps performed:
1. Iterates over all PNG images in the `/images` folder that follow the
   naming convention: `country_<CountryName>.png`.
2. For each image:
   - Loads the sketch and converts it to grayscale.
   - Creates multiple augmented variations using a transformation pipeline:
     - Resizing to 224x224 pixels.
     - Random rotation and perspective distortion.
     - Gaussian blur and sharpness adjustments.
3. Saves the original and augmented images into the dataset structure:

    ./dataset/
        train/
            CountryA/
                CountryA_0.png
                CountryA_1.png
                ...
            CountryB/
                ...

Purpose:
This file is used to enrich the dataset with **augmented samples** of real
sketches, improving the robustness and generalization of the YOLOv8
classification model.
"""
import os
from PIL import Image
import torchvision.transforms as T
import cv2 
import numpy as np

class PencilSketch:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):
        if np.random.rand() > self.p:
            return img  # no effect

        # Convert PIL -> numpy
        img_np = np.array(img.convert("L"))  # grayscale
        inverted = 255 - img_np
        blur = cv2.GaussianBlur(inverted, (21, 21), 0)
        sketch = cv2.divide(img_np, 255 - blur, scale=256)

        # Convert back to PIL (RGB)
        return Image.fromarray(sketch).convert("RGB")
    
    
base_dir = "./dataset"
train_ratio = 0.8

transform = T.Compose([
    T.Resize((224, 224)),   
    T.RandomRotation(15),
    T.RandomPerspective(distortion_scale=0.3, p=0.3),
    T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.3),
    T.RandomAdjustSharpness(sharpness_factor=2, p=0.3),
    PencilSketch(p=0.5),
])

image_dir = "./images"

for filename in os.listdir(image_dir):
    if filename.startswith('country_') and filename.endswith('.png'):
        country = filename[len('country_'):-len('.png')]

        path = os.path.join(image_dir, filename)
        img = Image.open(path).convert("L")   # grayscale
        all_imgs = [img]

        for i in range(1, 10):
            all_imgs.append(transform(img))

        for i, im in enumerate(all_imgs):
            subset = "train" 
            out_dir = os.path.join(base_dir, subset, country)
            os.makedirs(out_dir, exist_ok=True)
            im.save(os.path.join(out_dir, f"{country}_{i}.png"))
