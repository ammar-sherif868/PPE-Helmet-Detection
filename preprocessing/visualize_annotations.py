import os
import cv2
import xml.etree.ElementTree as ET

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGE_PATH = os.path.join(BASE_DIR, "dataset_raw", "images")
ANNOTATION_PATH = os.path.join(BASE_DIR, "dataset_raw", "annotations")


def main():
    xml_file = sorted(f for f in os.listdir(ANNOTATION_PATH) if f.endswith(".xml"))[0]
    xml_path = os.path.join(ANNOTATION_PATH, xml_file)

    tree = ET.parse(xml_path)
    root = tree.getroot()

    image_filename = root.find("filename").text
    image_path = os.path.join(IMAGE_PATH, image_filename)
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    print(image_filename, img.shape)

    for obj in root.findall("object"):
        label = obj.find("name").text
        bndbox = obj.find("bndbox")

        xmin = int(bndbox.find("xmin").text)
        ymin = int(bndbox.find("ymin").text)
        xmax = int(bndbox.find("xmax").text)
        ymax = int(bndbox.find("ymax").text)

        color = (0, 255, 0) if label == "helmet" else (0, 0, 255)
        cv2.rectangle(img, (xmin, ymin), (xmax, ymax), color, 2)
        cv2.putText(img, label, (xmin, max(15, ymin - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    cv2.imshow("Bounding Box", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
