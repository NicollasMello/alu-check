import os
from pathlib import Path
from typing import List

# ------------------ Configurações ------------------
DATASET_ROOT = Path("StarScan30")  # raiz do dataset
SPLITS = {"train", "valid", "val", "test"}  # 'valid' ou 'val' (ajusta conforme seu dataset)
TARGET_ID = 1
DRY_RUN = False  # True apenas lista o que faria; False escreve de fato
BACKUP_EXT = ".bak"
# ---------------------------------------------------

# Lista fornecida (caminhos relativos a images/<split>/...):
IMAGENS_ALVO: List[str] = [
    r"train\1ddd104a__star-scan%5CIMG_20250401_140638541_BURST030.jpg",
    r"train\4cf612eb__star-scan%5CIMG_20250401_140638541_BURST005.jpg",
    r"train\5ead21cd__star-scan%5CIMG_20250401_140638541_BURST007.jpg",
    r"train\7d1400d7__star-scan%5CIMG_20250401_140638541_BURST000_COVER.jpg",
    r"train\8e7c7bb9__star-scan%5CIMG_20250401_140638541_BURST029.jpg",
    r"train\39bf50c6__star-scan%5CIMG_20250401_140638541_BURST032.jpg",
    r"train\85ea3fd0__star-scan%5CIMG_20250401_140638541_BURST036.jpg",
    r"train\97c06ce2__star-scan%5CIMG_20250401_140638541_BURST051.jpg",
    r"train\290b07f5__star-scan%5CIMG_20250401_140638541_BURST037.jpg",
    r"train\392e5df0__star-scan%5CIMG_20250401_140638541_BURST117.jpg",
    r"train\2332ab63__star-scan%5CIMG_20250401_140638541_BURST033.jpg",
    r"train\694023a9__star-scan%5CIMG_20250401_140638541_BURST038.jpg",
    r"train\9763269a__star-scan%5CIMG_20250401_140638541_BURST125.jpg",
    r"train\a4e15853__star-scan%5CIMG_20250401_140638541_BURST034.jpg",
    r"train\acc76d25__star-scan%5CIMG_20250401_140638541_BURST004.jpg",
    r"train\c4a1890e__star-scan%5CIMG_20250401_140638541_BURST002.jpg",
    r"train\d7466f97__star-scan%5CIMG_20250401_140638541_BURST006.jpg",
    r"train\f937e979__star-scan%5CIMG_20250401_140638541_BURST031.jpg",
    r"valid\1a64b0a3__star-scan%5CIMG_20250401_140638541_BURST003.jpg",
    r"valid\3ed4b58d__star-scan%5CIMG_20250401_140638541_BURST035.jpg",
    r"valid\35d61255__star-scan%5CIMG_20250401_140638541_BURST071.jpg",
    r"valid\b98e831a__star-scan%5CIMG_20250401_140638541_BURST001.jpg",
    r"valid\c10bf6bc__star-scan%5CIMG_20250401_140638541_BURST154.jpg",
]

def caminho_label_para(imagem_rel: str) -> Path:
    """
    Recebe 'train\\arquivo.jpg' e retorna labels/<split>/arquivo.txt
    dentro de DATASET_ROOT.
    """
    # Normaliza separadores e extrai split/nome
    img_rel_path = Path(imagem_rel)
    split = img_rel_path.parts[0]
    if split not in SPLITS:
        # alguns datasets usam 'val' ao invés de 'valid'
        split = "val" if split == "valid" else split

    base = img_rel_path.stem  # nome do arquivo sem extensão
    label_path = DATASET_ROOT / split /"labels"  / f"{base}.txt"
    return label_path

def reescrever_label_id_1(label_path: Path) -> bool:
    """
    Reescreve a 1ª coluna para TARGET_ID em todas as linhas do label.
    Retorna True se arquivo foi atualizado, False caso não exista.
    """
    if not label_path.exists():
        print(f"[WARN] Label não encontrada: {label_path}")
        return False

    try:
        with open(label_path, "r", encoding="utf-8") as f:
            linhas = f.readlines()
    except Exception as e:
        print(f"[ERRO] Falha ao ler {label_path}: {e}")
        return False

    novas_linhas = []
    alterado = False

    for ln in linhas:
        s = ln.strip()
        if not s:
            novas_linhas.append(ln)
            continue

        partes = s.split()
        if len(partes) == 0:
            novas_linhas.append(ln)
            continue

        # Só altera a primeira coluna (id)
        try:
            _ = int(float(partes[0]))  # valida id atual (suporta '67.0')
        except ValueError:
            # linha inválida (mantém como está e avisa)
            print(f"[WARN] Linha inválida preservada em {label_path.name}: '{s}'")
            novas_linhas.append(ln)
            continue

        if partes[0] != str(TARGET_ID):
            partes[0] = str(TARGET_ID)
            alterado = True

        novas_linhas.append(" ".join(partes) + "\n")

    if alterado:
        if DRY_RUN:
            print(f"[DRY] Atualizaria: {label_path}")
        else:
            # Backup
            bak_path = label_path.with_suffix(label_path.suffix + BACKUP_EXT)
            try:
                if not bak_path.exists():
                    bak_path.write_text("".join(linhas), encoding="utf-8")
                # Escreve atualizado
                label_path.write_text("".join(novas_linhas), encoding="utf-8", newline="\n")
                print(f"[OK] Atualizado: {label_path}")
            except Exception as e:
                print(f"[ERRO] Escrevendo {label_path}: {e}")
                return False
    else:
        print(f"[SKIP] Já estava com ID {TARGET_ID}: {label_path}")

    return True

def main():
    total = 0
    feitos = 0
    faltantes = 0

    for img_rel in IMAGENS_ALVO:
        total += 1
        lbl = caminho_label_para(img_rel)
        ok = reescrever_label_id_1(lbl)
        if ok:
            feitos += 1
        else:
            faltantes += 1

    print("\n===== RESUMO =====")
    print(f"Arquivos alvo: {total}")
    print(f"Labels atualizadas/checadas: {feitos}")
    print(f"Labels faltando/erro: {faltantes}")
    print(f"Destino raiz: {DATASET_ROOT}\\labels\\<split>\\<arquivo>.txt")
    print(f"ID aplicado: {TARGET_ID}")
    print(f"DRY_RUN: {DRY_RUN}")

if __name__ == "__main__":
    main()
