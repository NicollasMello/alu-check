from ultralytics import YOLO
if __name__ == '__main__':
    model = YOLO("./runs/detect/train69/weights/fe.pt")  # ou best_mae.pt
    model.val(data="./StarScan30/data.yaml", split="val", plots=True, save_json=True, conf=0.25, iou=0.6)
