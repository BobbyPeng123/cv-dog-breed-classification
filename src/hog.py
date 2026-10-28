from pathlib import Path
from skimage.io import imread
from skimage.transform import resize
from skimage.color import rgb2gray
from skimage.feature import hog
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
IMG_ROOT = REPO.parent / "images" / "Images"
IMG_SIZE = 128

def calculate_hog(path):
    img = imread(IMG_ROOT / path)
    img = resize(img, (IMG_SIZE, IMG_SIZE))
    # only convert to grayscale if image has color
    if img.ndim == 3:
        img = rgb2gray(img[:, :, :3])
    fd = hog(img, orientations=9, pixels_per_cell=(16, 16),
                        cells_per_block=(2, 2))
    return fd


# calculate HOG features for each image and combine them
def calculate_features(df):
    features = []
    for path in df["path"]:
        features.append(calculate_hog(path))
    return np.array(features)


def main():
    df = pd.read_csv(REPO / "data" / "splits.csv")
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]

    # calculate HOG features for each image in each split
    train_features = calculate_features(train_df)
    val_features = calculate_features(val_df)
    test_features = calculate_features(test_df)

    # save the features
    save_to = REPO / "data" / "features"
    save_to.mkdir(parents=True, exist_ok=True)
    np.save(save_to / "train_hog.npy", train_features)
    np.save(save_to / "val_hog.npy", val_features)
    np.save(save_to / "test_hog.npy", test_features)
    # save breeds too
    # Store labels as fixed-width Unicode rather than a pickled object array.
    np.save(save_to / "train_breeds.npy", train_df["breed"].to_numpy(dtype=str))
    np.save(save_to / "val_breeds.npy", val_df["breed"].to_numpy(dtype=str))
    np.save(save_to / "test_breeds.npy", test_df["breed"].to_numpy(dtype=str))

    print("train:", train_features.shape)
    print("val:", val_features.shape)
    print("test:", test_features.shape)


if __name__ == "__main__":
    main()
