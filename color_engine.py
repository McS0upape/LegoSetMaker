"""
Moteur de correspondance de couleurs LEGO.
Charge la palette officielle Rebrickable et trouve la couleur LEGO
la plus proche pour n'importe quel pixel RGB, en utilisant
la distance CIE Lab (perceptuellement uniforme).
"""

import csv
import numpy as np
from pathlib import Path

# Conversion RGB -> XYZ -> Lab (D65 illuminant)
def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convertit un tableau (..., 3) RGB [0-255] en CIE Lab."""
    rgb = rgb.astype(np.float64) / 255.0

    # sRGB linearisation
    mask = rgb > 0.04045
    rgb[mask] = ((rgb[mask] + 0.055) / 1.055) ** 2.4
    rgb[~mask] = rgb[~mask] / 12.92

    # RGB -> XYZ (matrice D65)
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ])
    xyz = rgb @ M.T

    # Normalisation D65
    xyz /= np.array([0.95047, 1.00000, 1.08883])

    # XYZ -> Lab
    epsilon = 0.008856
    kappa = 903.3
    mask2 = xyz > epsilon
    f = np.where(mask2, np.cbrt(xyz), (kappa * xyz + 16.0) / 116.0)

    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


class LegoColorEngine:
    """
    Charge la palette LEGO et mappe chaque pixel à la couleur la plus proche.
    Usage :
        engine = LegoColorEngine()
        color_id, color_name, rgb = engine.nearest(np.array([255, 100, 50]))
    """

    DATA_PATH = Path(__file__).parent / "data" / "lego_colors.csv"

    def __init__(self, exclude_trans: bool = True):
        self.colors = self._load(exclude_trans)
        # Pré-calcul Lab de toute la palette
        palette_rgb = np.array([c["rgb"] for c in self.colors], dtype=np.float64)
        self._palette_lab = _rgb_to_lab(palette_rgb)

    def _load(self, exclude_trans: bool) -> list[dict]:
        colors = []
        with open(self.DATA_PATH, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            seen_rgb = set()
            for row in reader:
                if exclude_trans and row["is_trans"] == "t":
                    continue
                hex_color = row["rgb"].strip()
                if len(hex_color) != 6:
                    continue
                rgb = (
                    int(hex_color[0:2], 16),
                    int(hex_color[2:4], 16),
                    int(hex_color[4:6], 16),
                )
                # Dédoublonnage sur RGB pour garder une entrée par couleur unique
                if rgb in seen_rgb:
                    continue
                seen_rgb.add(rgb)
                colors.append({
                    "id": int(row["id"]),
                    "name": row["name"],
                    "rgb": list(rgb),
                    "hex": hex_color,
                })
        return colors

    def nearest(self, rgb: np.ndarray) -> dict:
        """
        Trouve la couleur LEGO la plus proche.
        rgb : array [R, G, B] valeurs 0-255
        Retourne le dict couleur : {id, name, rgb, hex}
        """
        pixel_lab = _rgb_to_lab(rgb.astype(np.float64).reshape(1, 3)).reshape(3)
        diffs = self._palette_lab - pixel_lab
        distances = np.sum(diffs ** 2, axis=1)
        idx = int(np.argmin(distances))
        return self.colors[idx]

    def map_image(self, pixel_array: np.ndarray) -> np.ndarray:
        """
        Mappe un tableau (H, W, 3) RGB vers les couleurs LEGO les plus proches.
        Retourne un tableau (H, W, 3) avec les RGB LEGO correspondants.
        """
        H, W, _ = pixel_array.shape
        flat = pixel_array.reshape(-1, 3).astype(np.float64)
        flat_lab = _rgb_to_lab(flat)                       # (N, 3)
        # Distance vectorisée : (N, P) avec P = nombre de couleurs palette
        diffs = flat_lab[:, np.newaxis, :] - self._palette_lab[np.newaxis, :, :]
        distances = np.sum(diffs ** 2, axis=2)             # (N, P)
        indices = np.argmin(distances, axis=1)             # (N,)
        palette_rgb = np.array([c["rgb"] for c in self.colors], dtype=np.uint8)
        result = palette_rgb[indices].reshape(H, W, 3)
        return result

    def map_image_with_ids(self, pixel_array: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Comme map_image mais retourne aussi la grille d'IDs de couleurs (H, W).
        """
        H, W, _ = pixel_array.shape
        flat = pixel_array.reshape(-1, 3).astype(np.float64)
        flat_lab = _rgb_to_lab(flat)
        diffs = flat_lab[:, np.newaxis, :] - self._palette_lab[np.newaxis, :, :]
        distances = np.sum(diffs ** 2, axis=2)
        indices = np.argmin(distances, axis=1)
        palette_rgb = np.array([c["rgb"] for c in self.colors], dtype=np.uint8)
        palette_ids = np.array([c["id"] for c in self.colors], dtype=np.int32)
        result_rgb = palette_rgb[indices].reshape(H, W, 3)
        result_ids = palette_ids[indices].reshape(H, W)
        return result_rgb, result_ids

    def color_by_id(self, color_id: int) -> dict | None:
        for c in self.colors:
            if c["id"] == color_id:
                return c
        return None

    def count_colors(self, id_grid: np.ndarray) -> dict:
        """Compte les pièces nécessaires par couleur depuis une grille d'IDs."""
        unique, counts = np.unique(id_grid, return_counts=True)
        result = {}
        for uid, cnt in zip(unique, counts):
            color = self.color_by_id(int(uid))
            name = color["name"] if color else f"ID {uid}"
            result[name] = int(cnt)
        return dict(sorted(result.items(), key=lambda x: -x[1]))
