import os
import random
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Augment ONLY the training split of the minority class to prevent data leakage into val/test
TRAIN_NO_HELMET_PATH = os.path.join(BASE_DIR, "dataset_split", "train", "no_helmet")
AUG_PREFIXES = ("flip_", "bright_", "rot_")


def horizontal_flip(img):
    return cv2.flip(img, 1)


def adjust_brightness(img):
    value = random.randint(-40, 40)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    v = np.clip(v.astype(np.int32) + value, 0, 255).astype(np.uint8)
    final_hsv = cv2.merge((h, s, v))
    return cv2.cvtColor(final_hsv, cv2.COLOR_HSV2BGR)


def rotate(img):
    angle = random.randint(-15, 15)
    h, w = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(img, matrix, (w, h))


def main():
    if not os.path.isdir(TRAIN_NO_HELMET_PATH):
        raise FileNotFoundError(
            f"Training directory not found: {TRAIN_NO_HELMET_PATH}. Run split_dataset.py first."
        )

    print("Starting training-only augmentation for no_helmet class...")

    # Only augment base images (skip previously augmented files if re-run)
    images = [
        f for f in sorted(os.listdir(TRAIN_NO_HELMET_PATH))
        if not f.startswith(AUG_PREFIXES)
    ]

    count = 0
    for img_name in images:
        img_path = os.path.join(TRAIN_NO_HELMET_PATH, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue

        cv2.imwrite(os.path.join(TRAIN_NO_HELMET_PATH, f"flip_{img_name}"), horizontal_flip(img))
        cv2.imwrite(os.path.join(TRAIN_NO_HELMET_PATH, f"bright_{img_name}"), adjust_brightness(img))
        cv2.imwrite(os.path.join(TRAIN_NO_HELMET_PATH, f"rot_{img_name}"), rotate(img))
        count += 1

    print(f"Augmentation completed. Base images processed: {count}")
    print(f"Total train/no_helmet images: {len(os.listdir(TRAIN_NO_HELMET_PATH))}")


if __name__ == "__main__":
    main()
