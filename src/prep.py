"""
shared data loading and splitting for the fashion-mnist project.

every notebook should get its data from load_splits() in this file.
that way all four of us train and evaluate on the exact same
train / validation / test split, so our results can be compared fairly.

how to use it from a notebook inside notebooks/:
    import sys; sys.path.append("..")
    from src.prep import load_splits
    d = load_splits()
    xtr, ytr = d["X_train"], d["y_train"]   # fit models on this
    xva, yva = d["X_val"], d["y_val"]       # pick hyperparameters with this
    xte, yte = d["X_test"], d["y_test"]     # only use once, at the very end

do not change anything in here without telling the group, because it
changes everyone's numbers.
"""
import gzip
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

# fixed random seed so the train / validation split is identical on every laptop
SEED = 178

# the 4 .gz files from the fashion-mnist repo (data/fashion/) go in data/
DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# label number -> clothing type, from the official fashion-mnist readme
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

# every image is 28 x 28 grayscale pixels, stored flattened as 784 numbers
IMG_SHAPE = (28, 28)


def read_idx(kind, data_dir=DATA_DIR):
    """
    reads the official binary files. kind is "train" (60,000 images) or
    "t10k" (the official 10,000 image test set). returns raw pixels 0 to 255.
    this is the same logic as utils/mnist_reader.py in the fashion-mnist repo.
    """
    # the first 8 bytes of the label file and 16 bytes of the image file are a header, skip them
    with gzip.open(data_dir / f"{kind}-labels-idx1-ubyte.gz", "rb") as f:
        y = np.frombuffer(f.read(), dtype=np.uint8, offset=8)
    with gzip.open(data_dir / f"{kind}-images-idx3-ubyte.gz", "rb") as f:
        X = np.frombuffer(f.read(), dtype=np.uint8, offset=16).reshape(len(y), 784)
    return X, y


def load_splits(val_frac=0.2, seed=SEED, data_dir=DATA_DIR):
    """
    the one function every modeling notebook should call.

    split:
    * test = the official 10,000 test images. the project description says to
      use the dataset's own test set when it has one. used once at the very end.
    * the official 60,000 training images are split 80 / 20 into
      train (48,000) and validation (12,000) for picking hyperparameters.
      stratify keeps exactly the same class balance in both.

    pixels are scaled from 0..255 to 0..1. no other preprocessing is needed:
    every feature is already on the same scale, there are no missing values,
    and the classes are perfectly balanced.
    """
    X_full, y_full = read_idx("train", data_dir)
    X_test, y_test = read_idx("t10k", data_dir)

    X_train, X_val, y_train, y_val = train_test_split(
        X_full, y_full, test_size=val_frac, stratify=y_full, random_state=seed)

    # float32 halves memory compared to float64 and is what pytorch expects
    scale = lambda X: (X / 255.0).astype(np.float32)
    return {
        "X_train": scale(X_train), "y_train": y_train.astype(np.int64),
        "X_val": scale(X_val), "y_val": y_val.astype(np.int64),
        "X_test": scale(X_test), "y_test": y_test.astype(np.int64),
    }


def as_images(X):
    """turns flat rows of 784 pixels back into 28 x 28 images, for plotting or a cnn."""
    return X.reshape(-1, *IMG_SHAPE)
