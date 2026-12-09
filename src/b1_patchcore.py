"""Construction de la banque complète B1 sans modifier PatchCore Vanilla."""

from pathlib import Path
from typing import Sequence

import torch

from src.b1_augmentation import B1_DEFAULT_SEED, augment_reference_images
from src.patchcore import BATCH_SIZE, PATCH_GRID, extract_patches
from src.preprocessing import preprocess


EXPECTED_FEATURE_DIM = 384
VIEWS_PER_REFERENCE_IMAGE = 2
PATCHES_PER_IMAGE = PATCH_GRID[0] * PATCH_GRID[1]


def build_invariant_memory_bank(
    image_paths: Sequence[str | Path],
    feature_extractor,
    batch_size: int = BATCH_SIZE,
    seed: int = B1_DEFAULT_SEED,
) -> torch.Tensor:
    """Construit la banque B1 complète depuis les images normales de référence.

    Pour chaque chemin source, ``augment_reference_images`` fournit l'image
    originale et une seule variante photométrique. Chaque lot contient au plus
    ``batch_size`` paires (donc deux vues par image source). Les deux vues
    passent par le prétraitement Vanilla puis par ``extract_patches``.

    La fonction renvoie tous les patches, sans coreset. L'appelant peut ensuite
    appliquer le coreset Vanilla avec ``select_coreset(bank, ratio=0.05,
    seed=42)``. Les chemins fournis doivent provenir du split ``reference``;
    cette fonction valide les fichiers lors de l'augmentation, mais ne peut
    pas déduire leur appartenance à un split à partir d'un chemin seul.
    """
    if isinstance(image_paths, (str, Path)):
        raise ValueError("image_paths doit être une séquence de chemins, pas un chemin unique.")
    try:
        paths = list(image_paths)
    except TypeError:
        raise ValueError("image_paths doit être une séquence de chemins d'images.") from None
    if not paths:
        raise ValueError("La liste des images de référence ne peut pas être vide.")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size doit être un entier strictement positif.")

    # Les dix options et leur répartition sont centralisées dans le module B1.
    # Les sources sont validées avant chargement par augment_reference_images.
    pairs = augment_reference_images(paths, seed=seed)
    if len(pairs) != len(paths):
        raise ValueError("B1 doit produire exactement une paire par image source.")

    patch_batches = []
    for start in range(0, len(pairs), batch_size):
        pair_batch = pairs[start:start + batch_size]

        # Garder les vues côte à côte rend leur provenance prévisible :
        # originale, variante, puis paire suivante.
        images = [
            image
            for pair in pair_batch
            for image in (pair.original, pair.augmented)
        ]
        image_batch = torch.stack([preprocess(image) for image in images])
        patches = extract_patches(image_batch, feature_extractor)

        expected_rows = (
            len(pair_batch) * VIEWS_PER_REFERENCE_IMAGE * PATCHES_PER_IMAGE
        )
        if patches.ndim != 2 or patches.shape != (expected_rows, EXPECTED_FEATURE_DIM):
            raise ValueError(
                "Forme de patches B1 inattendue : "
                f"{tuple(patches.shape)}; attendu ({expected_rows}, "
                f"{EXPECTED_FEATURE_DIM})."
            )
        patch_batches.append(patches)

    return torch.cat(patch_batches, dim=0)
