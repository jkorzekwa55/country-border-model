"""
transform_geojson.py

This script generates a dataset of country border sketches from GeoJSON files
and applies data augmentations to prepare them for training a classification model.

Steps performed:
1. Reads a GeoJSON file of country boundaries (from GeoBoundaries).
2. Filters countries to a predefined list (`allowed_countries`).
3. For each country:
   - Extracts and plots the boundary geometry using GeoPandas.
   - Saves the result as a clean black-and-white border sketch.
4. Applies a series of transformations to simulate realistic user sketches:
   - Resizing, random rotation, and perspective distortion.
   - Gaussian blur and sharpness adjustments.
   - Custom augmentations:
     - `LineThickness`: randomly dilates/erodes borders.
     - `PencilSketch`: simulates hand-drawn pencil effect.
5. Saves the original and augmented images into a dataset structure:

    ./dataset/
        train/
            CountryA/
                CountryA_0.png
                CountryA_1.png
                ...
            CountryB/
                ...
        (validation split can be added separately)

Purpose:
This file creates the **training dataset** of border sketches used to train
the YOLOv8 classification model in this project.
"""
import geopandas as gpd
import matplotlib.pyplot as plt
import os
from PIL import Image
import torchvision.transforms as T
import cv2 
import numpy as np

allowed_countries = [
    'Argentina', 'Australia', 'Austria', 'Bangladesh', 'Belgium',
    'Brazil', 'Canada', 'Chile', 'China', 'Czech Republic',
    'Denmark', 'Egypt', 'Finland', 'France', 'Germany',
    'Greece', 'Hungary', 'India', 'Indonesia', 'Iran',
    'Israel', 'Italy', 'Japan', 'Kenya', 'Malaysia',
    'Mexico', 'Morocco', 'Netherlands', 'New Zealand', 'Nigeria',
    'Norway', 'Pakistan', 'Philippines', 'Poland', 'Portugal',
    'Russia', 'Saudi Arabia', 'Singapore', 'South Africa', 'South Korea',
    'Spain', 'Sweden', 'Switzerland', 'Thailand', 'Turkey',
    'Ukraine', 'United Arab Emirates', 'United Kingdom', 'United States', 'Vietnam'
]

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

class LineThickness:
    def __call__(self, img):
        img_np = np.array(img.convert("L"))
        if np.random.rand() < 0.5:
            kernel = np.ones((2,2), np.uint8)
            img_np = cv2.dilate(img_np, kernel, iterations=1)
        else:
            kernel = np.ones((2,2), np.uint8)
            img_np = cv2.erode(img_np, kernel, iterations=1)
        return Image.fromarray(img_np).convert("RGB")
    
    
base_dir = "./dataset"
train_ratio = 0.8

transform = T.Compose([
    T.Resize((224, 224)),
    T.RandomRotation(15, fill=255),  # white gaps, not black
    T.RandomPerspective(distortion_scale=0.3, p=0.3, fill=255),
    T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.3),
    T.RandomAdjustSharpness(sharpness_factor=2, p=0.3),
    LineThickness(),
    PencilSketch(p=0.5),
])

gdf = gpd.read_file("geoBoundaries.geojson")
gdf = gdf.to_crs(epsg=3857)

for idx, row in gdf.iterrows():
    country = row["shapeName"]

    if country not in allowed_countries:
        continue

    temp_dir = "./temp"
    os.makedirs(temp_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(3, 3))
    gpd.GeoSeries(row.geometry.boundary).plot(ax=ax, color="black", linewidth=2)
    plt.axis("off")
    path = os.path.join(temp_dir, f"{country}_0.png")
    plt.savefig(path, bbox_inches='tight', pad_inches=0)
    plt.close()

    img = Image.open(path).convert("L")   # grayscale
    img = img.resize((224, 224))
    img.save(path)
    all_imgs = [img]
    for i in range(1, 7):
        all_imgs.append(transform(img))

    for i, im in enumerate(all_imgs):
        subset = "train" 
        out_dir = os.path.join(base_dir, subset, country)
        os.makedirs(out_dir, exist_ok=True)
        im.save(os.path.join(out_dir, f"{country}_{i}.png"))