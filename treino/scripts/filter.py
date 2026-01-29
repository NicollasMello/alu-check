import os
import shutil

# Configurações
DATASET_DIRS = [
    r"StarScan30/train",  # pasta base do conjunto de treino
    r"StarScan30/valid",  # pasta base do conjunto de validação
    r"StarScan30/test"   # pasta base do conjunto de validação
]
IDS_PERMITIDOS = {12, 14, 11}  # coloque aqui os IDs que deseja manter

# Extensões de imagem suportadas
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

def processar_dataset(base_dir):
    labels_dir = os.path.join(base_dir, "labels")
    images_dir = os.path.join(base_dir, "images")

    if not os.path.exists(labels_dir) or not os.path.exists(images_dir):
        print(f"[AVISO] Pastas não encontradas em {base_dir}, ignorando.")
        return 0

    removidos = 0

    for label_file in os.listdir(labels_dir):
        if not label_file.endswith(".txt"):
            continue

        label_path = os.path.join(labels_dir, label_file)
        with open(label_path, "r") as f:
            linhas = f.readlines()

        # Verifica se algum ID permitido está presente
        ids_presentes = {int(linha.split()[0]) for linha in linhas if linha.strip()}
        if not (ids_presentes & IDS_PERMITIDOS):
            # Nenhum ID permitido → remover label + imagem correspondente
            os.remove(label_path)
            nome_base = os.path.splitext(label_file)[0]

            for ext in IMG_EXTS:
                img_path = os.path.join(images_dir, nome_base + ext)
                if os.path.exists(img_path):
                    os.remove(img_path)

            removidos += 1

    return removidos

if __name__ == "__main__":
    total_removidos = 0
    for pasta in DATASET_DIRS:
        total_removidos += processar_dataset(pasta)

    print(f"[INFO] Remoção concluída. Total de imagens removidas: {total_removidos}")
