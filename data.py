import os
import glob
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

DATA_DIR = os.environ.get("UTKFACE_DIR", "data/UTKFace")
IMG_SIZE = 50
SEED = 42

BINS = [(0, 2), (3, 7), (8, 14), (15, 20), (21, 27), (28, 45), (46, 65), (66, 200)]
CLASS_NAMES = ["0-2", "3-7", "8-14", "15-20", "21-27", "28-45", "46-65", "66+"]


def parse_age(path):
    try:
        return int(os.path.basename(path).split("_")[0])
    except ValueError:
        return None


def age_to_bin(age):
    for i, (lo, hi) in enumerate(BINS):
        if lo <= age <= hi:
            return i
    return None


def load_dataset(data_dir=DATA_DIR, img_size=IMG_SIZE):
    """Load images as grayscale, resized, scaled 0-1. Returns X, y."""
    X, y = [], []
    for path in glob.glob(os.path.join(data_dir, "*.jpg")):
        age = parse_age(path)
        if age is None:
            continue
        label = age_to_bin(age)
        if label is None:
            continue
        try:
            img = Image.open(path).convert("L").resize((img_size, img_size))
        except Exception:
            continue
        X.append(np.asarray(img, dtype="float32") / 255.0)
        y.append(label)
    return np.array(X)[..., np.newaxis], np.array(y)


def split_data(X, y, seed=SEED):
    """70% train, 15% val, 15% test, same age-bin mix in each."""
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=seed)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed)
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_augmentation():
    """Random flip + rotation up to +/-40 degrees (training only)."""
    import tensorflow as tf
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(40 / 360),
    ])


if __name__ == "__main__":
    X, y = load_dataset()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    print("Total images:", len(X))
    print("Train / Val / Test:", len(X_train), len(X_val), len(X_test))
    print("Images per bin:", dict(zip(CLASS_NAMES, np.bincount(y))))