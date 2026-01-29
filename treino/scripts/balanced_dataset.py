import os
import cv2
import albumentations as A
import shutil

# CONFIGURAÇÕES
IMAGES_DIR = "StarScan28/train/images"
LABELS_DIR = "StarScan28/train/labels"
OUTPUT_IMAGES_DIR = "datasets_balanced/images"
OUTPUT_LABELS_DIR = "datasets_balanced/labels"
MINORITY_CLASSES = [67, 68]  # IDs da IN-003 e IN-012 (exemplo)
AUG_PER_IMAGE = 10  # Quantas versões criar por imagem

# Cria pastas de saída
os.makedirs(OUTPUT_IMAGES_DIR, exist_ok=True)
os.makedirs(OUTPUT_LABELS_DIR, exist_ok=True)

# Augmentations
transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.GaussNoise(p=0.3),
    A.Rotate(limit=15, p=0.3),
    A.MotionBlur(p=0.2),
], bbox_params=A.BboxParams(
    format='yolo',
    label_fields=['class_labels'],
    min_visibility=0.3,  # só mantém caixas que ainda são visíveis
    clip=True  # força os valores entre 0.0 e 1.0
))

def yolo_to_alb(bboxes):
    return [(x[1], x[2], x[3], x[4]) for x in bboxes]

def load_labels(label_path):
    with open(label_path, "r") as f:
        lines = f.read().strip().splitlines()
    bboxes = []
    for line in lines:
        parts = line.split()
        class_id = int(parts[0])
        if class_id in MINORITY_CLASSES:
            bbox = [class_id] + list(map(float, parts[1:]))
            bboxes.append(bbox)
    return bboxes

def save_augmented(img, bboxes, class_labels, filename, count):
    new_name = f"{filename}_aug{count}.jpg"
    new_lbl = f"{filename}_aug{count}.txt"

    img_path = os.path.join(OUTPUT_IMAGES_DIR, new_name)
    lbl_path = os.path.join(OUTPUT_LABELS_DIR, new_lbl)

    cv2.imwrite(img_path, img)

    with open(lbl_path, "w") as f:
        for cls, box in zip(class_labels, bboxes):
            f.write(f"{cls} {' '.join(f'{v:.6f}' for v in box)}\n")

# Processamento
for file in os.listdir(LABELS_DIR):
    if not file.endswith(".txt"):
        continue

    label_path = os.path.join(LABELS_DIR, file)
    image_path = os.path.join(IMAGES_DIR, file.replace(".txt", ".jpg"))

    if not os.path.exists(image_path):
        image_path = image_path.replace(".jpg", ".png")
        if not os.path.exists(image_path):
            continue

    boxes = load_labels(label_path)
    if not boxes:
        continue  # pula se não for da minoria

    # Copia imagem e rótulo original
    shutil.copy(image_path, os.path.join(OUTPUT_IMAGES_DIR, os.path.basename(image_path)))
    shutil.copy(label_path, os.path.join(OUTPUT_LABELS_DIR, os.path.basename(label_path)))

    image = cv2.imread(image_path)
    h, w = image.shape[:2]
    alb_boxes = yolo_to_alb(boxes)
    class_labels = [b[0] for b in boxes]

    for i in range(AUG_PER_IMAGE):
        transformed = transform(image=image, bboxes=alb_boxes, class_labels=class_labels)
        if not transformed["bboxes"]:
            continue
        save_augmented(
            transformed["image"],
            transformed["bboxes"],
            transformed["class_labels"],
            file.replace(".txt", ""),
            i
        )

print("✅ Dataset balanceado gerado em:", OUTPUT_IMAGES_DIR)