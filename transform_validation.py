"""
transform_validation.py

Creates the validation images in `./dataset_v2/val/<Country>/`:

- `<Country>_sketch.png`: the hand-drawn validation sketch (from `./sketches_val`)
- `<Country>_border.png`: the real border (from `./images`), not stretched

Both are centred and rescaled the same way as the training images and the app.
The validation sketches must never be copied into `./sketches`, which is used
for training.
"""
from pathlib import Path

from PIL import Image

from transform_images import normalize_drawing

SKETCHES = Path("sketches_val")
BORDERS = Path("images")
OUTPUT = Path("dataset_v2/val")

# Countries whose real border is used for validation
BORDER_COUNTRIES = [
    "Argentina", "Australia", "Austria", "Bangladesh", "Belgium",
    "Brazil", "Chile", "China", "Egypt", "Finland",
    "Germany", "Greece", "Hungary", "India", "Indonesia",
    "Iran", "Italy", "Japan", "Kenya", "Malaysia",
    "Mexico", "Morocco", "Nigeria", "Pakistan", "Philippines",
    "Poland", "Russia", "Singapore", "Spain", "Sweden",
    "Switzerland", "Thailand", "Turkey", "Ukraine", "United Arab Emirates",
    "Vietnam",
]


def save(source, country, kind):
    out_dir = OUTPUT / country
    out_dir.mkdir(parents=True, exist_ok=True)
    normalize_drawing(Image.open(source).convert("L")).save(out_dir / f"{country}_{kind}.png")


def main():
    if OUTPUT.exists():
        raise SystemExit(f"{OUTPUT} already exists. Rename or remove it first.")
    sketches = sorted(SKETCHES.glob("*.png"))
    if not sketches:
        raise SystemExit(f"No drawings found in {SKETCHES}.")

    for path in sketches:
        save(path, path.stem, "sketch")
    for country in BORDER_COUNTRIES:
        save(BORDERS / f"country_{country}.png", country.replace(" ", "_"), "border")
    print(f"Saved {len(sketches)} sketches and {len(BORDER_COUNTRIES)} real borders to {OUTPUT}")


if __name__ == "__main__":
    main()
