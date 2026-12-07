"""Transformations et niveaux du notebook d'?clairage Bottle."""

import numpy as np
from PIL import Image, ImageEnhance


BRIGHTNESS_FACTORS = [0.5, 0.7, 1.0, 1.3, 1.5]

def apply_brightness(image, factor):

    enhancer = ImageEnhance.Brightness(image)

    return enhancer.enhance(factor)


CONTRAST_FACTORS = [0.5, 0.7, 1.0, 1.3, 1.5]

def apply_contrast(image, factor):

    enhancer = ImageEnhance.Contrast(image)

    return enhancer.enhance(factor)


GAMMA_FACTORS = [0.5, 0.7, 1.0, 1.5, 2.0]

def apply_gamma(image, gamma):

    # Conversion en tableau NumPy
    image_array = np.array(image, dtype=np.float32)

    # Normalisation entre 0 et 1
    image_array = image_array / 255.0

    # Correction Gamma
    corrected = np.power(image_array, gamma)

    # Retour entre 0 et 255
    corrected = np.clip(
        np.rint(corrected * 255),
        0,
        255
    ).astype(np.uint8)

    return Image.fromarray(corrected)


TEMPERATURE_FACTORS = [-0.30, -0.15, 0.0, 0.15, 0.30]

def apply_color_temperature(image, factor):

    # Conversion en tableau NumPy
    image_array = np.array(
        image.convert("RGB"),
        dtype=np.float32
    )

    # Modification du canal rouge
    image_array[:, :, 0] *= (1 + factor)

    # Le canal vert reste inchangé

    # Modification du canal bleu
    image_array[:, :, 2] *= (1 - factor)

    # Limitation des intensités
    image_array = np.clip(
        np.rint(image_array), 0, 255
    ).astype(np.uint8)

    return Image.fromarray(image_array)


SHADING_FACTORS = [0.0, 0.2, 0.4, 0.6, 0.8]

def apply_directional_shading(image, factor):

    # Conversion en tableau NumPy
    image_array = np.array(
        image.convert("RGB"),
        dtype=np.float32
    )

    height, width, channels = image_array.shape

    # Création d'un gradient horizontal
    gradient = np.linspace(
        1 - factor,
        1 + factor,
        width,
        dtype=np.float32
    )

    # Création du masque d'éclairage
    shading_mask = np.tile(
        gradient, (height, 1)
    )

    shading_mask = shading_mask[:, :, np.newaxis]

    # Application du masque
    modified_image = image_array * shading_mask

    # Limitation des intensités
    modified_image = np.clip(
        np.rint(modified_image),
        0,
        255
    ).astype(np.uint8)

    return Image.fromarray(modified_image)


# Les niveaux incluent la condition neutre de chaque transformation.
TRANSFORMATIONS = {
    "Brightness": (apply_brightness, BRIGHTNESS_FACTORS),
    "Contrast": (apply_contrast, CONTRAST_FACTORS),
    "Gamma": (apply_gamma, GAMMA_FACTORS),
    "Color Temperature": (apply_color_temperature, TEMPERATURE_FACTORS),
    "Directional Shading": (apply_directional_shading, SHADING_FACTORS),
}
