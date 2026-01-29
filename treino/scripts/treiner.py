
from ultralytics.data.build import YOLODataset
import ultralytics.data.build as build
from treino.weighted_dataset import YOLOWeightedDataset


# Monkey-patch a classe base

from ultralytics import YOLO
build.YOLODataset = YOLOWeightedDataset
if __name__ == '__main__':
    model =  YOLO("yolov8n.pt")
    model.train(data="StarScan29/data.yaml", epochs=20, imgsz=640, batch=8)
    model.trainer.train_loader.dataset

