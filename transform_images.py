"""
transform_images.py

Creates the training images from the original hand drawings in `./sketches`.

For each drawing (`sketches/<Country>/<name>.png`) it saves the original plus
nine altered copies to `./dataset_v2/train/<Country>/<name>_<0-9>.png`.

Each copy is:
1. Randomly rotated and tilted, with the gaps filled in white.
2. Drawn with a slightly thicker line in some copies. The app enlarges small
   drawings, which makes their lines thicker too.
3. Centred and rescaled to 224x224, the same way as the app does before
   predicting (`country-draw/src/utils/normalizeDrawing.ts`). Keep the two in sync.
4. Sometimes blurred, sharpened or given a pencil effect.

The script never writes to `./sketches`, and stops if the output folder exists.
"""
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

SOURCE = Path("sketches")
OUTPUT = Path("dataset_v2/train")
COPIES = 9
SEED = 0

SIZE = 224   # the model's input size
FILL = 0.85  # the drawing's longest side fills 85% of the image
WHITE = 255


def normalize_drawing(img):
    """Crop to the drawing, then centre and rescale it without stretching."""
    pixels = np.array(img)
    rows, cols = np.where(pixels < 200)  # dark pixel = drawn line
    if len(rows) == 0:
        raise ValueError("empty drawing")
    crop = img.crop((cols.min(), rows.min(), cols.max() + 1, rows.max() + 1))
    scale = SIZE * FILL / max(crop.size)
    size = [max(1, round(side * scale)) for side in crop.size]
    out = Image.new("L", (SIZE, SIZE), WHITE)
    out.paste(crop.resize(size, Image.Resampling.BILINEAR), [(SIZE - side) // 2 for side in size])
    return out


class ThickerLine:
    def __call__(self, img):
        width = random.choice([1, 1, 2, 3])  # 1 = unchanged
        return Image.fromarray(cv2.erode(np.array(img), np.ones((width, width), np.uint8)))


class PencilSketch:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        pixels = np.array(img)
        blur = cv2.GaussianBlur(255 - pixels, (21, 21), 0)
        return Image.fromarray(cv2.divide(pixels, 255 - blur, scale=256))


augment = T.Compose([
    T.Pad(80, fill=WHITE),  # room to rotate without cutting off the drawing
    T.RandomRotation(15, interpolation=T.InterpolationMode.BILINEAR, fill=WHITE),
    T.RandomPerspective(distortion_scale=0.3, p=0.3, fill=WHITE),
    ThickerLine(),
    normalize_drawing,
    T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.3),
    T.RandomAdjustSharpness(sharpness_factor=2, p=0.3),
    PencilSketch(p=0.5),
])


def main():
    if OUTPUT.exists():
        raise SystemExit(f"{OUTPUT} already exists. Rename or remove it first.")
    drawings = sorted(SOURCE.glob("*/*.png"))
    if not drawings:
        raise SystemExit(f"No drawings found in {SOURCE}.")

    random.seed(SEED)
    torch.manual_seed(SEED)

    for path in drawings:
        img = Image.open(path).convert("L")
        out_dir = OUTPUT / path.parent.name
        out_dir.mkdir(parents=True, exist_ok=True)
        images = [normalize_drawing(img)] + [augment(img) for _ in range(COPIES)]
        for i, image in enumerate(images):
            image.save(out_dir / f"{path.stem}_{i}.png")

    print(f"Saved {len(drawings) * (COPIES + 1)} images from {len(drawings)} drawings to {OUTPUT}")


if __name__ == "__main__":
    main()
