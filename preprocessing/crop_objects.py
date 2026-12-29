import os
import cv2
import xml.etree.ElementTree as ET

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGE_PATH = os.path.join(BASE_DIR, "dataset_raw", "images")
ANNOTATION_PATH = os.path.join(BASE_DIR, "dataset_raw", "annotations")

HELMET_OUTPUT = os.path.join(BASE_DIR, "dataset_processed", "helmet")
NO_HELMET_OUTPUT = os.path.join(BASE_DIR, "dataset_processed", "no_helmet")

os.makedirs(HELMET_OUTPUT, exist_ok=True)
os.makedirs(NO_HELMET_OUTPUT, exist_ok=True)

xml_files = sorted(f for f in os.listdir(ANNOTATION_PATH) if f.endswith(".xml"))

count = 0

for xml_file in xml_files:
    xml_stem = os.path.splitext(xml_file)[0]
    xml_path = os.path.join(ANNOTATION_PATH, xml_file)
    tree = ET.parse(xml_path)
    root = tree.getroot()

    image_filename = root.find("filename").text
    image_path = os.path.join(IMAGE_PATH, image_filename)

    img = cv2.imread(image_path)
    if img is None:
        continue

    h, w = img.shape[:2]

    for idx, obj in enumerate(root.findall("object")):
        label = obj.find("name").text
        bndbox = obj.find("bndbox")

        xmin = max(0, int(bndbox.find("xmin").text))
        ymin = max(0, int(bndbox.find("ymin").text))
        xmax = min(w, int(bndbox.find("xmax").text))
        ymax = min(h, int(bndbox.find("ymax").text))

        cropped = img[ymin:ymax, xmin:xmax]

        # Quality checks
        if cropped.size == 0 or cropped.shape[0] < 20 or cropped.shape[1] < 20:
            continue

        # Label mapping
        if label == "helmet":
            save_dir = HELMET_OUTPUT
        elif label == "head":
            save_dir = NO_HELMET_OUTPUT
        else:
            continue

        # Deterministic name avoids duplicates on re-runs and preserves source image grouping
        filename = f"{xml_stem}_obj{idx}.jpg"
        cv2.imwrite(os.path.join(save_dir, filename), cropped)
        count += 1

print(f"\nTotal Cropped Images Created: {count}")
print("Helmet crops:", len(os.listdir(HELMET_OUTPUT)))
print("No-helmet crops:", len(os.listdir(NO_HELMET_OUTPUT)))
