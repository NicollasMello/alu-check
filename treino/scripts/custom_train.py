from ultralytics import YOLO
from ultralytics.data.dataset import YOLODataset
from treino.weighted_dataset import YOLOWeightedDataset
from ultralytics.cfg import get_cfg
from ultralytics.utils import DEFAULT_CFG
from ultralytics.data.build import build_dataloader

import torch

def custom_train():
    # Cria o modelo
    model = YOLO("runs/detect/train32/weights/last.pt")

    # Prepara a configuração
    args = get_cfg(DEFAULT_CFG)
    args.data = "StarScan29/data.yaml"
    args.imgsz = 416
    args.epochs = 20
    args.batch = 8

    # Cria o dataloader com seu dataset customizado
    dataset = YOLOWeightedDataset(img_path=args.data, imgsz=args.imgsz, hyp=args, augment=True, rect=False, cache=False, prefix='Train: ')
    sampler = torch.utils.data.WeightedRandomSampler(dataset.weights, num_samples=len(dataset.weights), replacement=True)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=args.batch, sampler=sampler, collate_fn=dataset.collate_fn)

    # Treina
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch)

if __name__ == '__main__':
    custom_train()
