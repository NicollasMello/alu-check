from ultralytics import YOLO

model = YOLO("yolo11n.pt")

if __name__ == '__main__':
    results = model.train(data="sku-110k.yaml", epochs=20, imgsz=640, batch=4)