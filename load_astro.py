import os
import csv
import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from photutils.detection import DAOStarFinder

sharp_path  = "/home/alex/Downloads/m31bK100.fits"
blurry_path = "/home/alex/Downloads/m31bK100_trim.fits"
output_dir  = "patches"
patch_size  = 64
target_base = 5000
star_thresh = 5.0
fwhm = 3.0

augmentations = {
    "original"  : lambda x: x,
    "rot90"     : lambda x: np.rot90(x, 1),
    "rot180"    : lambda x: np.rot90(x, 2),
    "rot270"    : lambda x: np.rot90(x, 3),
    "flip_h"    : lambda x: np.fliplr(x),
    "flip_v"    : lambda x: np.flipud(x),
    "flip_diag" : lambda x: x.T,
}
n_aug = len(augmentations)

def load_fits(path):
    with fits.open(path) as hdul:
        for hdu in hdul:
            if hdu.data is not None and hdu.data.ndim == 2:
                data = hdu.data.astype(np.float32)
                break
        else:
            raise ValueError(f"no 2-d image hdu found in {path}")
    data = (data - data.min()) / (data.max() - data.min())
    return data

sharp_data  = load_fits(sharp_path)
blurry_data = load_fits(blurry_path)

h, w = sharp_data.shape
half = patch_size // 2

print(f"sharp: {sharp_data.shape}, blurry: {blurry_data.shape}")


# patch extraction and validation

def extract_patch(data, cy, cx):
    return data[cy - half : cy + half, cx - half : cx + half].copy()

def is_valid(cy, cx):
    return cy - half >= 0 and cy + half <= h and cx - half >= 0 and cx + half <= w

    # generate grid patch centers

grid_centers = []
for i in range(0, h - patch_size + 1, patch_size):
    for j in range(0, w - patch_size + 1, patch_size):
        cy, cx = i + half, j + half
        if is_valid(cy, cx):
            grid_centers.append((cy, cx))

print(f"grid patches: {len(grid_centers)}")

# detect sources and generate source-centered patch centers

mean, median, std = sigma_clipped_stats(sharp_data, sigma=3.0)
dao     = DAOStarFinder(fwhm=fwhm, threshold=star_thresh * std)
sources = dao(sharp_data - median)

source_centers = []
if sources is not None:
    for row in sources:
        cy = int(round(row["y_centroid"]))
        cx = int(round(row["x_centroid"]))
        if is_valid(cy, cx):
            source_centers.append((cy, cx))

print(f"sources detected: {len(sources) if sources is not None else 0}  ->  valid: {len(source_centers)}")

# fill remaining quota with random patch centers

n_rand  = max(0, target_base - len(grid_centers) - len(source_centers))
exclude = set((cy // half, cx // half) for cy, cx in grid_centers + source_centers)
rng     = np.random.default_rng(42)

random_centers = []
attempts = 0
while len(random_centers) < n_rand and attempts < n_rand * 20:
    cy  = int(rng.integers(half, h - half))
    cx  = int(rng.integers(half, w - half))
    key = (cy // half, cx // half)
    if key not in exclude:
        random_centers.append((cy, cx))
        exclude.add(key)
    attempts += 1

print(f"random patches: {len(random_centers)}")


# combine all patch centers

all_centers = (
    [("grid",   cy, cx) for cy, cx in grid_centers]   +
    [("source", cy, cx) for cy, cx in source_centers] +
    [("random", cy, cx) for cy, cx in random_centers]
)
n_base  = len(all_centers)
n_total = n_base * n_aug

print(f"base patches: {n_base:,}  |  after augmentation: {n_total:,}")


# extract, augment, and save patches

for sub in ("sharp/fits", "blurry/fits"):
    os.makedirs(os.path.join(output_dir, sub), exist_ok=True)

sharp_fits_dir  = os.path.join(output_dir, "sharp",  "fits")
blurry_fits_dir = os.path.join(output_dir, "blurry", "fits")

sharp_stack  = []
blurry_stack = []
csv_rows     = []
count        = 0

for idx, (ptype, cy, cx) in enumerate(all_centers):
    sp = extract_patch(sharp_data,  cy, cx)
    bp = extract_patch(blurry_data, cy, cx)

    for aug_name, aug_fn in augmentations.items():
        sp_aug = aug_fn(sp).astype(np.float32)
        bp_aug = aug_fn(bp).astype(np.float32)
        fname  = f"{ptype}_{idx:05d}_{aug_name}.fits"

        fits.PrimaryHDU(sp_aug).writeto(os.path.join(sharp_fits_dir,  fname), overwrite=True)
        fits.PrimaryHDU(bp_aug).writeto(os.path.join(blurry_fits_dir, fname), overwrite=True)

        sharp_stack.append(sp_aug)
        blurry_stack.append(bp_aug)
        count += 1

        csv_rows.append({
            "patch_id"    : count,
            "type"        : ptype,
            "center_y"    : cy,
            "center_x"    : cx,
            "augmentation": aug_name,
            "filename"    : fname,
        })

    if (idx + 1) % 500 == 0 or idx + 1 == n_base:
        print(f"  [{idx+1:>5}/{n_base}] base patches — {count:,} total so far …")

print(f"\ndone! {count:,} patches extracted.")



# stack patches and save as npy arrays

sharp_arr  = np.stack(sharp_stack,  axis=0)
blurry_arr = np.stack(blurry_stack, axis=0)

np.save(os.path.join(output_dir, "sharp_patches.npy"),  sharp_arr)
np.save(os.path.join(output_dir, "blurry_patches.npy"), blurry_arr)

print(f"sharp_patches.npy  : {sharp_arr.shape}")
print(f"blurry_patches.npy : {blurry_arr.shape}")

# save patch metadata to csv

csv_path = os.path.join(output_dir, "patch_summary.csv")
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["patch_id", "type", "center_y", "center_x", "augmentation", "filename"])
    writer.writeheader()
    writer.writerows(csv_rows)

print(f"saved: {csv_path}")



