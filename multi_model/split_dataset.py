from collections import defaultdict

from torch.utils.data import Subset

import config


def split_train_validation(
    dataset,
    val_fraction=None,
):
    """
    Divide um PoreDataset em Train e Validation.

    A divisão é feita separadamente para cada amostra.

    Para cada sample, um bloco contínuo central de slices
    é reservado para validação.

    Exemplo:

        TRAIN | TRAIN | VAL | TRAIN | TRAIN

    Isso evita random split entre slices consecutivas.
    """

    if val_fraction is None:
        val_fraction = config.VAL_FRACTION

    if not 0 < val_fraction < 1:
        raise ValueError(
            "VAL_FRACTION deve estar entre 0 e 1."
        )

    # ========================================================
    # AGRUPA ÍNDICES POR AMOSTRA
    # ========================================================

    sample_indices = defaultdict(list)

    for dataset_index, item in enumerate(dataset.data):

        sample_name = item["sample"]

        sample_indices[sample_name].append(
            dataset_index
        )

    train_indices = []
    val_indices = []

    split_information = {}

    # ========================================================
    # SPLIT DE CADA AMOSTRA
    # ========================================================

    for sample_name, indices in sample_indices.items():

        n_total = len(indices)

        if n_total < 2:
            raise ValueError(
                f"Amostra '{sample_name}' possui somente "
                f"{n_total} imagem(ns)."
            )

        # ----------------------------------------------------
        # Número de slices para validação
        # ----------------------------------------------------

        n_val = int(
            round(
                n_total * val_fraction
            )
        )

        # Pelo menos uma slice
        n_val = max(
            1,
            n_val,
        )

        # Nunca deixa validation consumir toda a amostra
        n_val = min(
            n_val,
            n_total - 1,
        )

        # ----------------------------------------------------
        # Bloco central
        # ----------------------------------------------------

        center = n_total // 2

        val_start = (
            center - n_val // 2
        )

        val_end = (
            val_start + n_val
        )

        # Proteção de limites
        if val_start < 0:

            val_start = 0
            val_end = n_val

        if val_end > n_total:

            val_end = n_total
            val_start = (
                n_total - n_val
            )

        # ----------------------------------------------------
        # Índices
        # ----------------------------------------------------

        sample_val_indices = (
            indices[val_start:val_end]
        )

        sample_train_indices = (
            indices[:val_start]
            +
            indices[val_end:]
        )

        train_indices.extend(
            sample_train_indices
        )

        val_indices.extend(
            sample_val_indices
        )

        # ----------------------------------------------------
        # Informações
        # ----------------------------------------------------

        first_val_item = dataset.data[
            sample_val_indices[0]
        ]

        last_val_item = dataset.data[
            sample_val_indices[-1]
        ]

        split_information[
            sample_name
        ] = {

            "total": n_total,

            "train": len(
                sample_train_indices
            ),

            "val": len(
                sample_val_indices
            ),

            "val_start_position":
                val_start,

            "val_end_position":
                val_end - 1,

            "first_val_file":
                first_val_item["image"].name,

            "last_val_file":
                last_val_item["image"].name,
        }

    # ========================================================
    # SUBSETS
    # ========================================================

    train_subset = Subset(
        dataset,
        train_indices,
    )

    val_subset = Subset(
        dataset,
        val_indices,
    )

    return (
        train_subset,
        val_subset,
        split_information,
    )


# ============================================================
# CROSS-SAMPLE SPLIT
# ============================================================

def split_cross_sample(dataset, train_samples, val_samples):
    """Separa amostras inteiras entre treinamento e validação."""

    train_samples = set(train_samples)
    val_samples = set(val_samples)

    overlap = train_samples & val_samples
    if overlap:
        raise ValueError(
            "Amostras aparecem simultaneamente em TRAIN e VALIDATION: "
            f"{sorted(overlap)}"
        )

    train_indices = []
    val_indices = []
    found_samples = set()

    for dataset_index, item in enumerate(dataset.data):
        sample_name = item["sample"]
        found_samples.add(sample_name)

        if sample_name in train_samples:
            train_indices.append(dataset_index)
        elif sample_name in val_samples:
            val_indices.append(dataset_index)

    missing = (train_samples | val_samples) - found_samples
    if missing:
        raise ValueError(
            f"Amostras não encontradas no dataset: {sorted(missing)}"
        )

    if not train_indices:
        raise ValueError("Train dataset ficou vazio.")
    if not val_indices:
        raise ValueError("Validation dataset ficou vazio.")

    train_subset = Subset(dataset, train_indices)
    val_subset = Subset(dataset, val_indices)

    split_information = {
        "mode": "cross_sample",
        "train_samples": sorted(train_samples),
        "val_samples": sorted(val_samples),
        "train_slices": len(train_indices),
        "val_slices": len(val_indices),
    }

    return train_subset, val_subset, split_information


# ============================================================
# PRINT
# ============================================================

def print_split_information(split_information):

    print("\n" + "=" * 70)
    print("TRAIN / VALIDATION SPLIT")
    print("=" * 70)

    if split_information.get("mode") == "cross_sample":
        print("\nMode: cross_sample")
        print(f"Train samples:      {split_information['train_samples']}")
        print(f"Validation samples: {split_information['val_samples']}")
        print(f"\nTOTAL TRAIN:      {split_information['train_slices']}")
        print(f"TOTAL VALIDATION: {split_information['val_slices']}")
        print("=" * 70)
        return

    total_train = 0
    total_val = 0

    for sample_name, info in split_information.items():
        print(f"\nSample: {sample_name}")
        print(f"Total:      {info['total']}")
        print(f"Train:      {info['train']}")
        print(f"Validation: {info['val']}")
        print("Validation block:")
        print(f"  {info['first_val_file']}")
        print("       ↓")
        print(f"  {info['last_val_file']}")

        total_train += info["train"]
        total_val += info["val"]

    print("\n" + "-" * 70)
    print(f"TOTAL TRAIN:      {total_train}")
    print(f"TOTAL VALIDATION: {total_val}")
    print("=" * 70)
