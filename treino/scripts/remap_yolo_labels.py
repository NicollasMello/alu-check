import argparse
from pathlib import Path
from datetime import datetime

# ===== CONFIGURAÇÃO DO MAPEAMENTO =====
# IDs antigos -> IDs novos
REMAP = {
    12: 0,   # SU-001
    67: 1,   # IN-003
    68: 2,   # IN-012
}
# IDs que serão DESCARTADOS (linhas removidas)
DROP = {22, 13}  # barra-nova, TB05 (pouquíssimas instâncias)

# Se aparecerem outros IDs que não estão em REMAP nem em DROP, eles são mantidos por padrão?
# Aqui vamos ALERTAR e manter a linha inalterada no dry-run; e NO APPLY vamos REMOVER (mais seguro).
# Mude KEEP_UNKNOWN=True se quiser manter desconhecidos.
KEEP_UNKNOWN = False

SPLITS = ["train", "valid", "test"]

def parse_label_line(line: str):
    parts = line.strip().split()
    if not parts:
        return None, None
    try:
        cls_id = int(parts[0])
        rest = parts[1:]
        if len(rest) < 4:
            return None, None
        return cls_id, rest
    except:
        return None, None

def remap_line(line: str):
    cls_id, rest = parse_label_line(line)
    if cls_id is None:
        return None, "invalid_format"

    if cls_id in DROP:
        return None, f"dropped:{cls_id}"

    if cls_id in REMAP:
        new_cls = REMAP[cls_id]
        return f"{new_cls} " + " ".join(rest), f"remapped:{cls_id}->{new_cls}"

    if KEEP_UNKNOWN:
        return line.strip(), f"kept_unknown:{cls_id}"
    else:
        return None, f"removed_unknown:{cls_id}"

def process_file(txt_path: Path, apply: bool, backup_dir: Path):
    original = txt_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    new_lines = []
    stats = {"remapped":0, "dropped":0, "removed_unknown":0, "kept_unknown":0, "invalid_format":0}

    for ln in original:
        new_ln, tag = remap_line(ln)
        if tag:
            if tag.startswith("remapped"):
                stats["remapped"] += 1
            elif tag.startswith("dropped"):
                stats["dropped"] += 1
            elif tag.startswith("removed_unknown"):
                stats["removed_unknown"] += 1
            elif tag.startswith("kept_unknown"):
                stats["kept_unknown"] += 1
            elif tag == "invalid_format":
                stats["invalid_format"] += 1

        if new_ln is not None:
            new_lines.append(new_ln)

    changed = (new_lines != original)

    if apply and changed:
        # backup
        rel = txt_path.relative_to(txt_path.parents[2]) if txt_path.parts[-3] in SPLITS else txt_path.name
        # tenta StarScan30/<split>/labels/xxx.txt -> mantém árvore no backup
        dest_backup = backup_dir / rel if isinstance(rel, Path) else backup_dir / txt_path.name
        dest_backup.parent.mkdir(parents=True, exist_ok=True)
        dest_backup.write_text("\n".join(original), encoding="utf-8")

        # escreve novo
        txt_path.write_text("\n".join(new_lines), encoding="utf-8")

    return changed, stats

def main():
    ap = argparse.ArgumentParser(description="Remapeia IDs de classes nos .txt (YOLO) para [0,1,2] e remove classes descartadas.")
    ap.add_argument("--root", required=True, help="Pasta raiz do dataset (ex.: ./StarScan30)")
    ap.add_argument("--apply", action="store_true", help="Aplicar mudanças (por padrão é dry-run)")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Root não encontrada: {root}")

    candidates = []
    for split in SPLITS:
        lbl = root / split / "labels"
        if lbl.is_dir():
            candidates.append(lbl)

    if not candidates:
        print(f"[ERRO] Não encontrei pastas de labels em {root}/{{train,valid,test}}/labels")
        return

    print(f"Root: {root}")
    print(f"Splits detectados: {[p.as_posix() for p in candidates]}")
    print(f"Remap: {REMAP} | Drop: {DROP} | KEEP_UNKNOWN={KEEP_UNKNOWN}")
    print("[MODO]", "APPLY (alterando arquivos)" if args.apply else "DRY-RUN (sem alterar)")

    backup_dir = None
    if args.apply:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_dir = root / f"_backup_labels_{ts}"
        backup_dir.mkdir(parents=True, exist_ok=True)
        print(f"Backup dos originais: {backup_dir}")

    total = {"files":0, "changed":0, "remapped":0, "dropped":0, "removed_unknown":0, "kept_unknown":0, "invalid_format":0}

    for lbl_dir in candidates:
        for txt in sorted(lbl_dir.glob("*.txt")):
            total["files"] += 1
            changed, st = process_file(txt, apply=args.apply, backup_dir=backup_dir if backup_dir else Path("."))
            if changed: total["changed"] += 1
            for k in ["remapped","dropped","removed_unknown","kept_unknown","invalid_format"]:
                total[k] += st[k]

    print("\n==== RELATÓRIO ====")
    for k,v in total.items():
        print(f"{k:16s}: {v}")

    print("\nPróximos passos:")
    print("1) Verifique algumas labels remapeadas (diff com backup).")
    print("2) Ajuste seu data.yaml para apenas 3 classes (SU-001, IN-003, IN-012).")
    print("3) Rode a auditoria novamente (dataset_audit_counts.csv deve ter só 3 colunas de classes).")
    print("4) Refaça o treino/val e confira o PR_curve com as 3 classes corretas.")

if __name__ == "__main__":
    main()
