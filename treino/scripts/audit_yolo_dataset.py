# audit_yolo_dataset.py (versão ajustada p/ train/images + train/labels como irmãos)
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
import yaml

def load_yaml(p: Path):
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def parse_line(line: str):
    # YOLO txt: class cx cy w h [opcional...]
    parts = line.strip().split()
    if not parts:
        return None
    try:
        cls = int(parts[0])
        if len(parts) < 5:
            return None
        bbox = list(map(float, parts[1:5]))
        return cls, bbox
    except Exception:
        return None

def bbox_checks(b):
    cx, cy, w, h = b
    return {
        "neg_values": any(v < 0 for v in (cx, cy, w, h)),
        "gt_one": any(v > 1 for v in (cx, cy, w, h)),
        "zero_area": (w <= 0) or (h <= 0),
        "out_of_bounds": (cx - w/2 < 0) or (cy - h/2 < 0) or (cx + w/2 > 1) or (cy + h/2 > 1),
    }

def audit_split(labels_dir: Path, valid_ids: set[int]):
    counts = Counter()
    file_stats = {
        "total_files": 0,
        "empty_files": 0,
        "lines_total": 0,
        "lines_invalid_format": 0,
        "boxes_neg_values": 0,
        "boxes_gt_one": 0,
        "boxes_zero_area": 0,
        "boxes_out_of_bounds": 0,
        "unknown_class_id": 0,
    }
    bad_files = defaultdict(list)
    per_file_class_presence = {}

    for txt in sorted(labels_dir.glob("*.txt")):
        file_stats["total_files"] += 1
        issues = []
        try:
            lines = [ln.strip() for ln in txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
        except Exception as e:
            bad_files[txt.as_posix()].append(f"read_error:{e}")
            continue

        if not lines:
            file_stats["empty_files"] += 1

        present = set()
        for ln in lines:
            file_stats["lines_total"] += 1
            parsed = parse_line(ln)
            if parsed is None:
                file_stats["lines_invalid_format"] += 1
                issues.append("invalid_format_line")
                continue

            cls, bbox = parsed
            if cls not in valid_ids:
                file_stats["unknown_class_id"] += 1
                issues.append(f"unknown_cls:{cls}")
            else:
                counts[cls] += 1
                present.add(cls)

            flags = bbox_checks(bbox)
            if flags["neg_values"]:
                file_stats["boxes_neg_values"] += 1
                issues.append("neg_values")
            if flags["gt_one"]:
                file_stats["boxes_gt_one"] += 1
                issues.append("gt_one")
            if flags["zero_area"]:
                file_stats["boxes_zero_area"] += 1
                issues.append("zero_area")
            if flags["out_of_bounds"]:
                file_stats["boxes_out_of_bounds"] += 1
                issues.append("out_of_bounds")

        if issues:
            bad_files[txt.as_posix()] = sorted(set(issues))
        per_file_class_presence[txt.as_posix()] = sorted(present)

    return counts, file_stats, bad_files, per_file_class_presence

def flatten_bad_files(per_split_bad):
    """
    Converte o dict de arquivos problematicos por split em uma lista plana.
    Retorna lista de dicts: {"split": split, "file": caminho, "issues": [..]}.
    """
    aggregated = []
    for split, files in per_split_bad.items():
        for path, issues in files.items():
            aggregated.append({"split": split, "file": path, "issues": issues})
    return aggregated

def resolve_split_paths(root: Path, split_value: str):
    """
    Resolve o caminho do split a partir do data.yaml.
    Aceita:
      - train: "train/images" (retorna path p/ images)
      - train: "train" (raiz do split com images/ e labels/)
      - caminhos absolutos ou relativos.
    """
    spath = Path(split_value)
    spath = spath if spath.is_absolute() else (root / spath)
    spath = spath.resolve()
    return spath

def find_label_dirs_for_split(root: Path, split_name: str, split_path: Path):
    """
    Estratégias tentadas (na ordem):
      1) <split_path>/labels
      2) se <split_path> terminar com "images": <split_path>/../labels
      3) <root>/labels/<split_name>
      4) se <split_path> já for "labels", usar ele mesmo
    Retorna lista (sem duplicatas) de diretórios existentes.
    """
    candidates = []

    # 1) split_path/labels
    d1 = split_path / "labels"
    if d1.is_dir():
        candidates.append(d1)

    # 2) images irmão -> labels irmão
    if split_path.name.lower() == "images" and split_path.parent.is_dir():
        d2 = split_path.parent / "labels"
        if d2.is_dir():
            candidates.append(d2)

    # 3) root/labels/split_name
    d3 = root / "labels" / split_name
    if d3.is_dir():
        candidates.append(d3)

    # 4) se já for labels
    if split_path.name.lower() == "labels" and split_path.is_dir():
        candidates.append(split_path)

    # remove duplicatas mantendo ordem
    seen = set()
    uniq = []
    for p in candidates:
        key = p.as_posix()
        if key not in seen:
            seen.add(key)
            uniq.append(p)
    return uniq

def main():
    ap = argparse.ArgumentParser(description="Auditoria de dataset YOLO: alinhamento de classes e sanity-checks")
    ap.add_argument("--data", required=True, help="caminho para data.yaml")
    ap.add_argument("--save_csv", default="dataset_audit_counts.csv", help="CSV de contagens por classe/split")
    args = ap.parse_args()

    data_yaml = Path(args.data).resolve()
    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml não encontrado: {data_yaml}")

    y = load_yaml(data_yaml)

    # raiz
    root = Path(y.get("path", data_yaml.parent)).resolve()

    # splits a partir do data.yaml (podem apontar para 'train' ou 'train/images')
    split_vals = {
        "train": y.get("train", "train"),
        "valid": y.get("val", y.get("valid", "valid")),
        "test":  y.get("test", "test"),
    }
    splits = {k: resolve_split_paths(root, v) for k, v in split_vals.items()}

    # names (lista ou dict)
    names_raw = y.get("names", {})
    if isinstance(names_raw, dict):
        names = {int(k): v for k, v in names_raw.items()}
    elif isinstance(names_raw, list):
        names = {i: n for i, n in enumerate(names_raw)}
    else:
        raise ValueError("Campo 'names' do data.yaml não reconhecido (use lista ou dict).")
    valid_ids = set(names.keys())

    print("=== DATA.YAML ===")
    print(f"path: {root}")
    for k, p in splits.items():
        print(f"{k:5s}: {p}")
    print(f"names: {names} (ids válidos: {sorted(valid_ids)})")
    print("=================\n")

    # localizar diretórios de labels para cada split
    label_dirs = {}
    for split_name, split_path in splits.items():
        dirs = find_label_dirs_for_split(root, split_name, split_path)
        label_dirs[split_name] = dirs
        if not dirs:
            print(f"[WARN] Não encontrei diretório de labels para '{split_name}'. "
                  f"Tentei: {split_path/'labels'}, {split_path.parent/'labels'} (se images), {root/'labels'/split_name}")

    # auditar
    per_split_counts = {}
    per_split_stats = {}
    per_split_bad = {}

    for split, dirs in label_dirs.items():
        if not dirs:
            continue
        counts = Counter()
        agg_stats = defaultdict(int)
        bad = {}
        for d in dirs:
            c, st, bf, _ = audit_split(d, valid_ids)
            counts.update(c)
            for k, v in st.items():
                agg_stats[k] += v
            bad.update(bf)
        per_split_counts[split] = counts
        per_split_stats[split] = dict(agg_stats)
        per_split_bad[split] = bad

    # sumário
    print("=== SUMÁRIO POR SPLIT (instâncias por classe) ===")
    for split in ["train", "valid", "test"]:
        counts = per_split_counts.get(split, Counter())
        total = sum(counts.values())
        print(f"\n[{split}] total instâncias: {total}")
        for cid in sorted(valid_ids):
            print(f"  - {names[cid]:>8s} (id={cid}): {counts.get(cid, 0)}")

    bad_file_list = flatten_bad_files(per_split_bad)

    # problemas
    print("\n=== PROBLEMAS ENCONTRADOS ===")
    for split in ["train", "valid", "test"]:
        st = per_split_stats.get(split, {})
        if any(st.values()):
            print(f"\n[{split}]")
            for k, v in st.items():
                if v > 0:
                    print(f"  {k}: {v}")
        bad = per_split_bad.get(split, {})
        if bad:
            print(f"  arquivos problemáticos (amostra até 10):")
            for i, (f, issues) in enumerate(list(bad.items())[:10]):
                print(f"    - {f}: {', '.join(issues)}")
            if len(bad) > 10:
                print(f"    ... (+{len(bad)-10} arquivos)")

    if bad_file_list:
        print("\nLista completa de arquivos problematicos:")
        for item in bad_file_list:
            print(f"  [{item['split']}] {item['file']}: {', '.join(item['issues'])}")
    else:
        print("\nNenhum arquivo problematico encontrado.")

    # CSV
    out_csv = Path(args.save_csv).resolve()
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["split"] + [f"{cid}:{names[cid]}" for cid in sorted(valid_ids)] + ["TOTAL"]
        w.writerow(header)
        for split in ["train", "valid", "test"]:
            counts = per_split_counts.get(split, Counter())
            row = [split] + [counts.get(cid, 0) for cid in sorted(valid_ids)] + [sum(counts.values())]
            w.writerow(row)
    print(f"\n[OK] CSV salvo em: {out_csv}")

    # alerta: classes ausentes no valid
    miss = [names[cid] for cid in sorted(valid_ids)
            if per_split_counts.get("valid", Counter()).get(cid, 0) == 0]
    if miss:
        print("\n[ALERTA] Classes sem NENHUMA instância no 'valid':", ", ".join(miss))
        print("         Isso zera o AP/PR curve dessas classes.")

    return bad_file_list

if __name__ == "__main__":
    main()
