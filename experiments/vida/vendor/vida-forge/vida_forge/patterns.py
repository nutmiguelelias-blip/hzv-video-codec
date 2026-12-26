"""Láminas procedurales. Solo el calificador debe recibir las respuestas."""

from operator import index

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _setup(seed, size):
    size = index(size)
    if not 128 <= size <= 1024 or size % 32:
        raise ValueError("size debe ser múltiplo de 32 entre 128 y 1024")
    # PCG64 acepta enteros no negativos, incluidas semillas de más de 64 bits.
    return np.random.Generator(np.random.PCG64(index(seed))), size


def make_chart(seed: int, size: int = 256) -> tuple[np.ndarray, dict]:
    """Devuelve RGB HWC float32 y la clave privada de corrección en formato JSON."""
    rng, size = _setup(seed, size)
    q, h = size // 4, size // 2
    pixels = np.empty((size, size), dtype=np.uint8)

    # Cada celda es un cuadrado uniforme, sin líneas que alteren su luminancia.
    n = 16
    bits = rng.integers(0, 2, (n, n), dtype=np.uint8)
    cell = h // n
    pixels[:h, :h] = (255 * (1 - bits)).repeat(cell, 0).repeat(cell, 1)

    # Estrella de Siemens y espiral, muestreadas en el centro de cada píxel.
    def polar(side):
        y, x = np.indices((side, side)) + 0.5 - side / 2
        return np.hypot(x, y) / (side / 2), np.arctan2(y, x)

    radius, angle = polar(h)
    pairs = int(rng.integers(12, 25))
    phase = rng.uniform(0, 2 * np.pi)
    star = (np.sin(pairs * angle + phase) > 0) * 255
    pixels[:h, h:] = np.where(radius <= 1, star, 128)

    radius, angle = polar(q)
    pixels[h:h+q, :q] = np.rint(127.5 * (1 + np.cos(10 * np.pi * radius - angle + phase)))
    y, x = np.indices((q, q)) + 0.5 - q / 2
    slope = float(rng.uniform(0.08, 0.26))
    pixels[h:h+q, q:h] = np.where(x > slope * y, 230, 25)
    pixels[h:h+q, h:h+q] = rng.integers(0, 256, (q, q), dtype=np.uint8)
    # El último cuadro se sobrescribe con figuras de color.
    pixels[h:h+q, h+q:] = 240

    # Dos rejillas de distinta frecuencia, por debajo del límite de Nyquist.
    cycles = [int(rng.integers(2, 5)), int(rng.integers(q // 4, q // 2))]
    for offset, freq in enumerate(cycles):
        left = h + offset * q
        wave = np.cos(2 * np.pi * freq * x / q + phase)
        pixels[h+q:, left:left+q] = np.rint(127.5 * (1 + wave))

    # Fuente integrada en Pillow. El escalado entero conserva el trazo de cada glifo.
    pixels[h+q:, :h] = 255
    image = Image.fromarray(pixels).convert("RGB")
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    digits = "0123456789"
    code = "".join(rng.choice(list(pool)) for pool in (letters, digits) * 3)
    font = ImageFont.load_default()
    x0, y0, x1, y1 = font.getbbox(code)
    label = Image.new("L", (x1 - x0, y1 - y0), 255)
    ImageDraw.Draw(label).text((-x0, -y0), code, font=font, fill=0)
    scale = min((h - 4) // label.width, (q - 4) // label.height)
    label = label.resize((label.width * scale, label.height * scale), Image.Resampling.NEAREST)
    left, top = (h - label.width) // 2, h + q + (q - label.height) // 2
    image.paste(label, (left, top))
    text_box = [left, top, left + label.width, top + label.height]

    draw = ImageDraw.Draw(image)
    shapes = []
    for i in range(4):
        left = h + q + (i % 2) * (q // 2) + 2
        top = h + (i // 2) * (q // 2) + 2
        right, bottom = left + q // 2 - 5, top + q // 2 - 5
        color = rng.integers(0, 201, 3).tolist()
        kind = str(rng.choice(["ellipse", "rectangle", "triangle"]))
        if kind == "triangle":
            draw.polygon([((left + right) // 2, top), (left, bottom), (right, bottom)],
                         fill=tuple(color))
        else:
            getattr(draw, kind)((left, top, right, bottom), fill=tuple(color))
        shapes.append({"kind": kind, "rgb": color, "box": [left, top, right + 1, bottom + 1]})

    key = {
        "version": 1,
        "size": size,
        "binary": {"box": [0, 0, h, h], "n": n,
                   "bits": ["".join(map(str, row)) for row in bits.tolist()]},
        "text": {"value": code, "box": text_box},
        "star_pairs": pairs,
        "edge_slope": slope,
        "cycles_per_tile": cycles,
        "shapes": shapes,
    }
    return np.asarray(image, dtype=np.float32) / 255, key


def ambiguous_pair(seed: int, size: int = 128) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dos originales RGB distintos con exactamente el mismo promedio por bloque."""
    rng, size = _setup(seed, size)
    shape = (size // 2, size // 2, 3)
    y = rng.integers(1, 8, shape).astype(np.float32) / 8
    # Elegir dos positivos y dos negativos de forma independiente por bloque.
    signs = np.array([[1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]], np.float32)
    offsets = signs[rng.integers(0, 3, shape)] * rng.choice(
        np.array([-1, 1], np.float32), size=shape
    )[..., None]
    delta = offsets.reshape(*shape, 2, 2).transpose(0, 3, 1, 4, 2).reshape(size, size, 3) / 8
    base = y.repeat(2, 0).repeat(2, 1)
    return base + delta, base - delta, y
