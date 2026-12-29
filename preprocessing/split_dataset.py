import os
import random
import shutil

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_HELMET = os.path.join(BASE_DIR, "dataset_processed", "helmet")
SOURCE_NO_HELMET = os.path.join(BASE_DIR, "dataset_processed", "no_helmet")
SPLIT_ROOT = os.path.join(BASE_DIR, "dataset_split")

SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15


def group_key(filename: str) -> str:
    """Extract the source image stem so all crops from one photo stay in one split."""
    stem = os.path.splitext(filename)[0]
    if "_obj" in stem:
        return stem.rsplit("_obj", 1)[0]
    return stem


def assign_global_splits(helmet_files, no_helmet_files, seed=SEED):
    """Assign every unique source image globally to train, val, or test."""
    all_groups = sorted({group_key(f) for f in helmet_files} | {group_key(f) for f in no_helmet_files})
    rng = random.Random(seed)
    rng.shuffle(all_groups)

    n = len(all_groups)
    train_end = int(n * TRAIN_RATIO)
    val_end = int(n * (TRAIN_RATIO + VAL_RATIO))

    split_map = {}
    for g in all_groups[:train_end]:
        split_map[g] = "train"
    for g in all_groups[train_end:val_end]:
        split_map[g] = "val"
    for g in all_groups[val_end:]:
        split_map[g] = "test"

    def bucket(files):
        buckets = {"train": [], "val": [], "test": []}
        for f in files:
            buckets[split_map[group_key(f)]].append(f)
        return buckets

    return bucket(helmet_files), bucket(no_helmet_files)


def copy_files(files, source_dir, dest_dir):
    os.makedirs(dest_dir, exist_ok=True)
    for file in files:
        shutil.copy2(os.path.join(source_dir, file), os.path.join(dest_dir, file))


def main():
    helmet_files = sorted(os.listdir(SOURCE_HELMET))
    no_helmet_files = sorted(os.listdir(SOURCE_NO_HELMET))

    print(f"Helmet images: {len(helmet_files)}")
    print(f"No-helmet images: {len(no_helmet_files)}")

    helmet_splits, no_splits = assign_global_splits(helmet_files, no_helmet_files, seed=SEED)

    for split_name in ("train", "val", "test"):
        copy_files(helmet_splits[split_name], SOURCE_HELMET, os.path.join(SPLIT_ROOT, split_name, "helmet"))
        copy_files(no_splits[split_name], SOURCE_NO_HELMET, os.path.join(SPLIT_ROOT, split_name, "no_helmet"))

    print("\nGlobal Source-Image Split Summary:")
    for split_name in ("train", "val", "test"):
        h = len(helmet_splits[split_name])
        nh = len(no_splits[split_name])
        print(f"  {split_name:5s}: helmet={h:6d} | no_helmet={nh:6d} | total={h + nh:6d}")

    print("\nDataset splitting completed successfully (zero source-image overlap across splits).")


if __name__ == "__main__":
    main()
