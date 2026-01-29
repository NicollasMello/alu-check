import os

# Configurações
DATASET_DIRS = [
    r"StarScan30/train",  # pasta base do conjunto de treino
    r"StarScan30/valid",
    r"StarScan30/test",# pasta base do conjunto de validação
]

# Mapeamento de classes
CLASS_MAP = {
    "12": "2",
}

def processar_labels(base_dir):
    labels_dir = os.path.join(base_dir, "labels")

    if not os.path.exists(labels_dir):
        print(f"[AVISO] Pasta de labels não encontrada: {labels_dir}")
        return 0

    alterados = 0

    for label_file in os.listdir(labels_dir):
        if not label_file.endswith(".txt"):
            continue

        label_path = os.path.join(labels_dir, label_file)
        with open(label_path, "r") as f:
            linhas = f.readlines()

        alterou = False
        novas_linhas = []
        for linha in linhas:
            partes = linha.strip().split()
            if partes and partes[0] in CLASS_MAP:
                partes[0] = CLASS_MAP[partes[0]]
                alterou = True
            novas_linhas.append(" ".join(partes) + "\n")

        if alterou:
            with open(label_path, "w") as f:
                f.writelines(novas_linhas)
            alterados += 1
            print(f"[✓] IDs atualizados: {label_path}")

    return alterados


if __name__ == "__main__":
    total_alterados = 0
    for pasta in DATASET_DIRS:
        total_alterados += processar_labels(pasta)

    print(f"[INFO] Total de arquivos alterados: {total_alterados}")
