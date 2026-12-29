import os
import shutil

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_HELMET = os.path.join(BASE_DIR, "dataset_processed", "helmet")
SOURCE_NO_HELMET = os.path.join(BASE_DIR, "dataset_processed", "no_helmet")
SOURCE_NO_HELMET_AUG = os.path.join(BASE_DIR, "dataset_processed", "no_helmet_aug")

DEST_HELMET = os.path.join(BASE_DIR, "dataset_final", "helmet")
DEST_NO_HELMET = os.path.join(BASE_DIR, "dataset_final", "no_helmet")


def main():
    os.makedirs(DEST_HELMET, exist_ok=True)
    os.makedirs(DEST_NO_HELMET, exist_ok=True)

    print("Starting final dataset build...")

    helmet_files = sorted(os.listdir(SOURCE_HELMET))
    print(f"Copying helmet images: {len(helmet_files)}")
    for file in helmet_files:
        shutil.copy2(os.path.join(SOURCE_HELMET, file), os.path.join(DEST_HELMET, file))
    print(f"Helmet copied: {len(helmet_files)}")

    no_helmet_original = sorted(os.listdir(SOURCE_NO_HELMET))
    no_helmet_aug = (
        sorted(f for f in os.listdir(SOURCE_NO_HELMET_AUG) if not f.startswith("orig_"))
        if os.path.isdir(SOURCE_NO_HELMET_AUG)
        else []
    )

    print("\nMerging no_helmet images:")
    print(f"Original: {len(no_helmet_original)}")
    print(f"Augmented (excluding orig_ duplicates): {len(no_helmet_aug)}")

    for file in no_helmet_original:
        shutil.copy2(os.path.join(SOURCE_NO_HELMET, file), os.path.join(DEST_NO_HELMET, file))
    for file in no_helmet_aug:
        shutil.copy2(os.path.join(SOURCE_NO_HELMET_AUG, file), os.path.join(DEST_NO_HELMET, file))

    print(f"No_helmet copied: {len(no_helmet_original) + len(no_helmet_aug)}")


if __name__ == "__main__":
    main()
