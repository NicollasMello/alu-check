import os, sys
import cv2
import numpy as np
import torch
import hashlib
from collections import Counter
from tkinter.filedialog import askopenfilename
from tkinter import Tk
from ultralytics import YOLO

# ==============================
# Paleta de cores (Ultralytics) + fallback
# ==============================
try:
    from ultralytics.utils.plotting import Colors
    _ULTRA_COLORS = Colors()
except Exception:
    _ULTRA_COLORS = None

def class_color(cid: int, name_lookup: dict) -> tuple:
    """
    Retorna cor BGR para a classe cid.
    Classe 2: vermelho fixo
    Demais: paleta Ultralytics ou fallback determinístico
    """
    if cid == 2:
        return (0, 0, 255)  # vermelho

    if _ULTRA_COLORS is not None:
        c = _ULTRA_COLORS(cid, bgr=True)
        return (int(c[0]), int(c[1]), int(c[2]))

    name = str(name_lookup.get(cid, cid))
    h = hashlib.md5(name.encode("utf-8")).hexdigest()
    b = int(h[0:2], 16)
    g = int(h[2:4], 16)
    r = int(h[4:6], 16)
    return (b, g, r)

# ==============================
# Utils
# ==============================
def resource_path(relative_path):
    base_path = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_path, relative_path)

def resize_image(image, max_width=1200, max_height=800):
    h, w = image.shape[:2]
    ratio = min(max_width / w, max_height / h)
    return cv2.resize(image, (int(w * ratio), int(h * ratio)), interpolation=cv2.INTER_AREA), ratio

def draw_button(image, text, rect, color=(0, 100, 200), text_color=(255, 255, 255)):
    x, y, w, h = rect
    cv2.rectangle(image, (x, y), (x + w, y + h), color, -1)
    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 50, 100), 2)
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, 0.6, 1)
    cv2.putText(image, text, (x + (w - tw)//2, y + (h + th)//2), font, 0.6, text_color, 1)
    return image

# ==============================
# Mouse / UI
# ==============================
button_clicked, button_rect = False, None
def mouse_callback(event, x, y, *_):
    global button_clicked, button_rect
    if event == cv2.EVENT_LBUTTONDOWN and button_rect:
        bx, by, bw, bh = button_rect
        if bx <= x <= bx + bw and by <= y <= by + bh:
            button_clicked = True

# ==============================
# Modelos
# ==============================
model = YOLO(resource_path("best.pt"))

device = 'cuda' if torch.cuda.is_available() else 'cpu'
try:
    model.to(device)
except Exception:
    pass
use_half = (device == 'cuda')

class_names = model.names

# Hiperparâmetros
MIN_CONF, MIN_IOU = 0.6, 0.5
IMGSZ = 1280
WIN_W, WIN_H = 1200, 800

# ==============================
# Janela e file dialog
# ==============================
cv2.namedWindow('StarScan POC')
cv2.setMouseCallback('StarScan POC', mouse_callback)
tk = Tk(); tk.withdraw()

# ==============================
# Loop principal
# ==============================
while True:
    file_path = askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")])
    if not file_path:
        break

    img = cv2.imread(file_path)
    if img is None:
        print("Erro ao carregar a imagem:", file_path)
        continue

    button_clicked = False

    # ---------- INFERÊNCIA ----------
    try:
        results = model(img, conf=MIN_CONF, iou=MIN_IOU, imgsz=IMGSZ, verbose=False, half=use_half)
    except TypeError:
        results = model(img, conf=MIN_CONF, iou=MIN_IOU, imgsz=IMGSZ, verbose=False)

    r0 = results[0]
    boxes = r0.boxes

    if boxes is None or len(boxes) == 0:
        counts = Counter()
    else:
        cls_ids = boxes.cls.detach().cpu().numpy().astype(int)
        counts = Counter(cls_ids)

    # ---------- DESENHO ----------
    img_with_boxes = r0.plot(labels=False)  # sem labels dentro das boxes

    # repinta as boxes da classe 2 em vermelho
    if boxes is not None and len(boxes) > 0:
        xyxy = boxes.xyxy.detach().cpu().numpy().astype(int)
        cls  = boxes.cls.detach().cpu().numpy().astype(int)
        thickness = max(2, int(min(img_with_boxes.shape[:2]) / 400))
        for (x1, y1, x2, y2), cid in zip(xyxy, cls):
            if cid == 2:
                cv2.rectangle(img_with_boxes, (x1, y1), (x2, y2), (0, 0, 255), thickness)

    disp, ratio = resize_image(img_with_boxes, WIN_W, WIN_H)

    # botão
    button_rect = (disp.shape[1] - 170, 20, 150, 40)
    disp = draw_button(disp, "Nova Imagem", button_rect)

    # ---------- Barra de informações ----------
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    font_thickness = 1
    spacing_x = 20
    spacing_y = 24
    margin_x = 20
    margin_y = 40
    chip = 12
    gap_chip_text = 8

    overlay = disp.copy()
    items = []
    total = sum(counts.values())
    if total == 0:
        items = [("Nada detectado", (255, 255, 255))]
    else:
        items.append((f"Total: {total}", (255, 255, 255)))
        ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        for cid, cnt in ordered:
            label_txt = f"{class_names.get(cid, str(cid))}: {cnt}"
            label_col = class_color(cid, class_names)
            items.append((label_txt, label_col))

    # quebra de linha e fundo
    x_cursor = margin_x
    y_cursor = margin_y
    max_width = disp.shape[1] - margin_x
    lines = [[]]
    for text, color in items:
        (tw, th), _ = cv2.getTextSize(text, font, font_scale, font_thickness)
        block_w = chip + gap_chip_text + tw
        if lines[-1]:
            block_w = spacing_x + block_w
        if x_cursor + block_w > max_width:
            lines.append([])
            x_cursor = margin_x
            block_w = chip + gap_chip_text + tw
        lines[-1].append((text, (tw, th), color))
        x_cursor += block_w

    def line_width(line):
        if not line: return 0
        widths = []
        for i, (_, (tw, _), _) in enumerate(line):
            w = chip + gap_chip_text + tw
            if i > 0: w += spacing_x
            widths.append(w)
        return sum(widths)

    total_h = len(lines) * spacing_y + 10
    max_line_w = max([line_width(ln) for ln in lines]) if lines else 0
    bg_w = min(max_line_w + 20, disp.shape[1] - 20)
    bg_x1, bg_y1 = 10, margin_y - 25
    bg_x2, bg_y2 = 10 + bg_w, margin_y - 25 + total_h

    cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), (0, 0, 0), -1)
    disp = cv2.addWeighted(disp, 0.3, overlay, 0.7, 0)

    # desenha quadrado + label na barra
    x_cursor = margin_x
    y_cursor = margin_y
    for line in lines:
        x_cursor = margin_x
        for i, (text, (tw, th), color) in enumerate(line):
            if i > 0:
                x_cursor += spacing_x
            cv2.rectangle(disp, (x_cursor, y_cursor - chip + 2),
                          (x_cursor + chip, y_cursor + 2), color, -1)
            cv2.rectangle(disp, (x_cursor, y_cursor - chip + 2),
                          (x_cursor + chip, y_cursor + 2), (30, 30, 30), 1)
            cv2.putText(disp, text, (x_cursor + chip + gap_chip_text, y_cursor),
                        font, font_scale, color, font_thickness)
            x_cursor += chip + gap_chip_text + tw
        y_cursor += spacing_y

    # ---------- Loop de exibição ----------
    while True:
        cv2.imshow('StarScan POC', disp)
        k = cv2.waitKey(30)
        if k & 0xFF == ord('q'):
            cv2.destroyAllWindows()
            sys.exit(0)
        if button_clicked or (k & 0xFF == ord('n')):
            break

cv2.destroyAllWindows()
