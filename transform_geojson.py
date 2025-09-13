import geopandas as gpd
import matplotlib.pyplot as plt
import os, random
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
    T.Resize((256, 256)),
    T.RandomRotation(10),
    # T.RandomHorizontalFlip(),
    T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.3),
    T.RandomAdjustSharpness(sharpness_factor=2, p=0.3),
    PencilSketch(p=0.5),
])

gdf = gpd.read_file("geoBoundaries.geojson")
gdf = gdf.to_crs(epsg=3857)

for idx, row in gdf.iterrows():
    country = row["shapeName"]

    temp_dir = "./temp"
    os.makedirs(temp_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(3, 3))
    gpd.GeoSeries(row.geometry.boundary).plot(ax=ax, color="black", linewidth=2)
    plt.axis("off")
    path = os.path.join(temp_dir, f"{country}_0.png")
    plt.savefig(path, bbox_inches='tight', pad_inches=0)
    plt.close()

    img = Image.open(path).convert("L")   # grayscale
    img = img.resize((256, 256))
    img.save(path)
    all_imgs = [img]
    for i in range(1, 20):
        all_imgs.append(transform(img))

    for i, im in enumerate(all_imgs):
        subset = "train" if random.random() < train_ratio else "val"
        out_dir = os.path.join(base_dir, subset, country)
        os.makedirs(out_dir, exist_ok=True)
        im.save(os.path.join(out_dir, f"{country}_{i}.png"))
