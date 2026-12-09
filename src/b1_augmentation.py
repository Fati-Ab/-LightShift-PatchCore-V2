"""Augmentations photométriques en mémoire pour la stratégie B1.

Ce module prépare, pour chaque image source, une paire composée de l'image
RGB originale et d'une unique variante augmentée. Les images restent en
mémoire : aucune image source ni aucun fichier de sortie n'est écrit sur disque.
"""

from dataclasses import dataclass
import math
from pathlib import Path
import random
from typing import Sequence

from PIL import Image

from src.lighting_shift import TRANSFORMATIONS
from src.preprocessing import load_image


# Les dix options modérées retenues pour le premier protocole B1 Bottle.
# Chaque option est représentée par le nom du dictionnaire TRANSFORMATIONS
# et le facteur transmis à sa fonction.
B1_AUGMENTATION_OPTIONS: tuple[tuple[str, float], ...] = (
    ("Brightness", 0.7),
    ("Brightness", 1.3),
    ("Contrast", 0.7),
    ("Contrast", 1.3),
    ("Gamma", 0.7),
    ("Gamma", 1.5),
    ("Color Temperature", -0.15),
    ("Color Temperature", 0.15),
    ("Directional Shading", 0.2),
    ("Directional Shading", 0.4),
)

B1_DEFAULT_SEED = 42


@dataclass(frozen=True)
class AugmentationAssignment:
    """Transformation attribuée à une image, avant son chargement."""

    source_path: Path
    transformation: str
    factor: float


@dataclass(frozen=True)
class AugmentedImagePair:
    """Image source et variante en mémoire, avec leur provenance.

    ``original`` est l'image RGB chargée depuis ``source_path``. ``augmented``
    est le résultat de la transformation indiquée par ``transformation`` et
    ``factor``. Les deux images sont des objets PIL distincts.
    """

    source_path: Path
    original: Image.Image
    augmented: Image.Image
    transformation: str
    factor: float


def _coerce_paths(image_paths: Sequence[str | Path]) -> tuple[Path, ...]:
    """Convertit les chemins sans consulter le système de fichiers."""
    try:
        paths = tuple(Path(path) for path in image_paths)
    except (TypeError, ValueError, OSError):
        raise ValueError("Les chemins d'images doivent être des chemins valides.") from None
    if not paths:
        raise ValueError("La liste des images de référence ne peut pas être vide.")
    return paths


def _validate_existing_image_paths(
    image_paths: Sequence[str | Path],
) -> tuple[Path, ...]:
    """Vérifie les fichiers avant leur chargement et renvoie les chemins résolus."""
    paths = _coerce_paths(image_paths)
    invalid_paths = [path for path in paths if not path.is_file()]
    if invalid_paths:
        details = ", ".join(str(path) for path in invalid_paths[:3])
        if len(invalid_paths) > 3:
            details += ", ..."
        raise FileNotFoundError(f"Image source absente ou invalide : {details}")

    return tuple(path.resolve() for path in paths)


def validate_augmentation_options(
    options: Sequence[tuple[str, float]] = B1_AUGMENTATION_OPTIONS,
) -> tuple[tuple[str, float], ...]:
    """Vérifie que chaque option existe dans ``TRANSFORMATIONS``.

    Cette validation évite notamment qu'une faute de nom ou un facteur non
    déclaré dans ``src/lighting_shift.py`` ne soit utilisé silencieusement.
    """
    if not options:
        raise ValueError("Il faut fournir au moins une option d'augmentation.")

    validated: list[tuple[str, float]] = []
    for option in options:
        try:
            name, raw_factor = option
            if isinstance(raw_factor, bool):
                raise ValueError
            factor = float(raw_factor)
        except (TypeError, ValueError):
            raise ValueError(
                f"Option invalide {option!r} : format attendu (nom, facteur)."
            ) from None

        if not isinstance(name, str) or name not in TRANSFORMATIONS:
            raise ValueError(f"Transformation photométrique inconnue : {name!r}.")
        if not math.isfinite(factor):
            raise ValueError(f"Facteur non fini pour {name!r} : {raw_factor!r}.")

        _, recognized_factors = TRANSFORMATIONS[name]
        if not any(math.isclose(factor, float(value), rel_tol=0.0, abs_tol=1e-12)
                   for value in recognized_factors):
            raise ValueError(
                f"Facteur {factor} non reconnu pour {name!r}; "
                f"facteurs disponibles : {list(recognized_factors)}."
            )
        validated.append((name, factor))

    if len(set(validated)) != len(validated):
        raise ValueError("Les options d'augmentation doivent être distinctes.")
    return tuple(validated)


def assign_balanced_augmentations(
    image_paths: Sequence[str | Path],
    seed: int = B1_DEFAULT_SEED,
    options: Sequence[tuple[str, float]] = B1_AUGMENTATION_OPTIONS,
) -> list[AugmentationAssignment]:
    """Attribue exactement une option à chaque image, aussi équitablement que possible.

    Si le nombre d'images n'est pas divisible par le nombre d'options, les
    effectifs des options diffèrent d'au plus une image. La graine rend
    l'attribution reproductible pour une même liste ordonnée de chemins.
    """
    # La planification n'ouvre pas les fichiers : des chemins fictifs sont
    # acceptés ici pour permettre de contrôler la répartition indépendamment.
    paths = _coerce_paths(image_paths)
    validated_options = validate_augmentation_options(options)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("La graine doit être un entier (booléen exclu).")

    rng = random.Random(seed)
    per_option, remainder = divmod(len(paths), len(validated_options))
    schedule = list(validated_options) * per_option
    if remainder:
        # Les options excédentaires sont choisies sans doublon pour garder
        # l'écart de fréquence entre options au plus égal à un.
        schedule.extend(rng.sample(list(validated_options), remainder))
    rng.shuffle(schedule)

    return [
        AugmentationAssignment(source_path=path, transformation=name, factor=factor)
        for path, (name, factor) in zip(paths, schedule)
    ]


def augment_reference_images(
    image_paths: Sequence[str | Path],
    seed: int = B1_DEFAULT_SEED,
    options: Sequence[tuple[str, float]] = B1_AUGMENTATION_OPTIONS,
) -> list[AugmentedImagePair]:
    """Charge les images normales et renvoie une originale + une variante par source.

    La fonction ne sauvegarde rien sur disque. La transformation est appliquée
    à une copie PIL de l'original, et les chemins, noms et facteurs restent
    attachés à chaque paire pour permettre une intégration ultérieure dans
    ``build_memory_bank``.
    """
    # Contrairement à la planification, cette fonction doit charger les images :
    # elle vérifie donc tous les fichiers avant de commencer le traitement.
    validated_paths = _validate_existing_image_paths(image_paths)
    assignments = assign_balanced_augmentations(validated_paths, seed, options)
    pairs: list[AugmentedImagePair] = []

    for assignment in assignments:
        original = load_image(assignment.source_path)
        transform, _ = TRANSFORMATIONS[assignment.transformation]
        augmented = transform(original.copy(), assignment.factor)
        if not isinstance(augmented, Image.Image):
            raise TypeError(
                f"La transformation {assignment.transformation!r} "
                "n'a pas renvoyé une image PIL."
            )

        pairs.append(AugmentedImagePair(
            source_path=assignment.source_path,
            original=original,
            augmented=augmented,
            transformation=assignment.transformation,
            factor=assignment.factor,
        ))

    return pairs
