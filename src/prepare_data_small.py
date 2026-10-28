# select 10 breeds for testing
# split the images into train/val/test sets

import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# find the location of the image folder
REPO = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = REPO.parent / "images"

# select 10 breeds, some looks similar, some looks different
BREEDS = [
    "Siberian_husky", "malamute",              
    "Labrador_retriever", "golden_retriever",   
    "Pembroke", "Cardigan",                  
    "pug", "beagle", "Chihuahua", "German_shepherd",
]

def main(root=DEFAULT_ROOT, seed: int = 100):
    img_dir = root / "Images"

    # find all folders of 10 breeds
    img_info = []
    for breed in BREEDS:
        breed_folder = None
        for f in img_dir.iterdir():
            if f.name.endswith("-" + breed):
                breed_folder = f

        # if didnt find the folder, report error
        if breed_folder is None:
            raise ValueError(f"Could not find folder for breed {breed}")

        # add all images to the list, path - breed
        # image_info = [(path, breed)]
        for img in breed_folder.iterdir():
            rel_path = breed_folder.name + "/" + img.name
            img_info.append((rel_path, breed))

    # create a table
    df = pd.DataFrame(img_info, columns=["path", "breed"])
    print(df.groupby("breed").size())


    # split the data into train/val/test
    train_df, rest_df = train_test_split(df, test_size=0.3, random_state=seed, shuffle=True, stratify=df["breed"])
    val_df, test_df = train_test_split(rest_df, test_size=0.5, random_state=seed, shuffle=True, stratify=rest_df["breed"])

    # give a label to each image
    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")

    # save the splits
    all_df = pd.concat([train_df, val_df, test_df])
    out_path = REPO / "data" / "splits.csv"
    all_df.to_csv(out_path, index=False)
    print(all_df.groupby(["breed", "split"]).size().unstack("split"))


if __name__ == "__main__":
    main()