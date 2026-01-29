"""
Redimensiona um dataset YOLO (imagens + labels .txt) gerando copias em multiplas escalas.
Mantem o dataset original intacto e salva as versoes reduzidas em subpastas separadas.

Modo recomendado (segue a estrutura do StarScan30: train/valid/test com images/ e labels/):
    python resize_starscan_dataset.py \
        --data treino/StarScan30/data.yaml \
        --out treino/dataset_resized \
        --scales 0.5 0.3

Modo manual (um par images/labels):
    python resize_starscan_dataset.py \
        --images ./algum_split/images \
        --labels ./algum_split/labels \
        --out ./dataset_resized \
        --scales 0.5 0.3

Requisitos: Pillow (pip install pillow) e PyYAML (pip install pyyaml)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List, Tuple

from PIL import Image
import yaml


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Duplica um dataset YOLO em multiplas escalas ajustando os labels."
    )
    ap.add_argument("--data", help="Caminho para data.yaml (estrutura com train/valid/test).")
    ap.add_argument("--images", help="Diretorio com as imagens (ex.: .../train/images).")
    ap.add_argument("--labels", help="Diretorio com os .txt YOLO (ex.: .../train/labels).")
    ap.add_argument("--out", default="dataset_resized", help="Diretorio base de saida.")
    ap.add_argument(
        "--scales",
        nargs="+",
        type=float,
        default=[0.5, 0.3],
        help="Fatores de escala (ex.: 0.5 0.3).",
    )
    return ap.parse_args()


def load_yaml(p: Path):
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def resolve_split_dirs(root: Path, split_path: Path) -> Tuple[Path, Path]:
    """
    Recebe um caminho de split (ex.: 'train' ou 'train/images') e retorna (images_dir, labels_dir).
    Se o caminho for a pasta de images, usa a labels irma; caso contrario assume split/images e split/labels.
    """
    if split_path.name.lower() == "images":
        images_dir = split_path
        labels_dir = split_path.parent / "labels"
    else:
        images_dir = split_path / "images"
        labels_dir = split_path / "labels"
    return images_dir.resolve(), labels_dir.resolve()


def splits_from_data_yaml(data_yaml: Path):
    y = load_yaml(data_yaml)
    root = Path(y.get("path", data_yaml.parent)).resolve()
    raw = {
        "train": y.get("train"),
        "valid": y.get("val", y.get("valid")),
        "test": y.get("test"),
    }
    splits = []
    for name, val in raw.items():
        if not val:
            continue
        spath = Path(val)
        spath = spath if spath.is_absolute() else (root / spath)
        images_dir, labels_dir = resolve_split_dirs(root, spath)
        splits.append((name, images_dir, labels_dir))
    return splits


def yolo_lines_to_boxes(lines: Iterable[str]) -> List[Tuple[int, float, float, float, float]]:
    boxes = []
    for ln in lines:
        parts = ln.strip().split()
        if len(parts) != 5:
            continue
        try:
            cls = int(parts[0])
            cx, cy, w, h = map(float, parts[1:])
            boxes.append((cls, cx, cy, w, h))
        except Exception:
            continue
    return boxes


def boxes_to_yolo_lines(boxes: Iterable[Tuple[int, float, float, float, float]]) -> List[str]:
    return [f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cls, cx, cy, w, h in boxes]


def resize_image(img_path: Path, scale: float, dest_path: Path) -> Tuple[int, int]:
    img = Image.open(img_path)
    w, h = img.size
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    resized = img.resize((new_w, new_h), Image.LANCZOS)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    resized.save(dest_path)
    return w, h


def adjust_labels(lbl_path: Path, orig_size: Tuple[int, int], scale: float, dest_path: Path) -> bool:
    """
    Recalcula os labels para a nova resolucao e grava no formato YOLO normalizado.
    Na pratica, como o formato e normalizado, os valores continuam equivalentes;
    recalculamos via coordenadas absolutas apenas para manter consistencia numerica.
    """
    if not lbl_path.exists():
        return False

    lines = lbl_path.read_text(encoding="utf-8").splitlines()
    boxes = yolo_lines_to_boxes(lines)
    if not boxes and lines:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_text("", encoding="utf-8")
        return True

    orig_w, orig_h = orig_size
    new_w, new_h = int(orig_w * scale), int(orig_h * scale)

    adjusted = []
    for cls, cx, cy, w, h in boxes:
        abs_cx = cx * orig_w
        abs_cy = cy * orig_h
        abs_w = w * orig_w
        abs_h = h * orig_h

        new_cx = abs_cx * scale / new_w
        new_cy = abs_cy * scale / new_h
        new_w_norm = abs_w * scale / new_w
        new_h_norm = abs_h * scale / new_h
        adjusted.append((cls, new_cx, new_cy, new_w_norm, new_h_norm))

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_text("\n".join(boxes_to_yolo_lines(adjusted)) + "\n", encoding="utf-8")
    return True


def process_scale_split(
    images_dir: Path, labels_dir: Path, out_base: Path, scale: float, split_name: str
) -> tuple[int, int, int]:
    out_images = out_base / f"scale_{scale}" / split_name / "images"
    out_labels = out_base / f"scale_{scale}" / split_name / "labels"

    processed = 0
    missing_labels = 0
    errors = 0

    for img_path in sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMG_EXTS):
        rel = img_path.relative_to(images_dir)
        dest_img = out_images / rel
        dest_lbl = out_labels / rel.with_suffix(".txt")
        lbl_path = labels_dir / rel.with_suffix(".txt")

        try:
            orig_size = resize_image(img_path, scale, dest_img)
        except Exception as e:
            print(f"[ERRO] Falha ao redimensionar {img_path}: {e}")
            errors += 1
            continue

        ok = adjust_labels(lbl_path, orig_size, scale, dest_lbl)
        if not ok:
            print(f"[WARN] Label ausente para {img_path.name}")
            missing_labels += 1

        processed += 1

    return processed, missing_labels, errors


def main():
    args = parse_args()
    scales = args.scales
    if any(s <= 0 for s in scales):
        raise SystemExit("Todos os fatores de escala devem ser > 0.")

    splits = []
    if args.data:
        data_yaml = Path(args.data).resolve()
        if not data_yaml.is_file():
            raise SystemExit(f"data.yaml nao encontrado: {data_yaml}")
        splits = splits_from_data_yaml(data_yaml)
    elif args.images and args.labels:
        splits = [("data", Path(args.images).resolve(), Path(args.labels).resolve())]
    else:
        raise SystemExit("Informe --data ou (--images e --labels).")

    out_base = Path(args.out).resolve()

    # validacao basica
    valid_splits = []
    for name, img_dir, lbl_dir in splits:
        if not img_dir.is_dir():
            print(f"[WARN] Ignorando split {name}: diretorio de imagens nao existe ({img_dir})")
            continue
        if not lbl_dir.is_dir():
            print(f"[WARN] Split {name} sem labels encontrados ({lbl_dir}) - ainda assim farei as imagens.")
        valid_splits.append((name, img_dir, lbl_dir))

    if not valid_splits:
        raise SystemExit("Nenhum split valido encontrado.")

    print("Splits a processar:")
    for name, img_dir, lbl_dir in valid_splits:
        print(f"  - {name}: images={img_dir}, labels={lbl_dir}")
    print(f"Saida base: {out_base}")
    print(f"Escalas: {scales}")

    report = []
    for scale in scales:
        print(f"\n[INFO] Processando escala {scale}...")
        for name, img_dir, lbl_dir in valid_splits:
            processed, missing_labels, errors = process_scale_split(img_dir, lbl_dir, out_base, scale, name)
            report.append((scale, name, processed, missing_labels, errors))

    print("\n=== RELATORIO ===")
    for scale, name, processed, missing_labels, errors in report:
        print(
            f"Escala {scale} | split {name}: {processed} imagens | "
            f"labels ausentes: {missing_labels} | erros: {errors}"
        )
    print(f"\nSaida gerada em: {out_base}")


if __name__ == "__main__":
    main()
