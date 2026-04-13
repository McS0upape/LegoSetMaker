"""
Construit la mosaïque LEGO à partir d'une image source.
Gère le redimensionnement, la pixelisation et l'export de l'aperçu.
"""

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from color_engine import LegoColorEngine


# Tailles standard des tableaux LEGO Art (en tenons / plots)
PRESET_SIZES = {
    "48x48  (~38 cm)":   (48, 48),
    "96x48  (~76x38 cm)": (96, 48),
    "96x96  (~76 cm)":   (96, 96),
    "64x64  (~51 cm)":   (64, 64),
    "32x32  (~25 cm)":   (32, 32),
    "custom":             None,
}

STUD_MM = 8  # 1 tenon = 8 mm sur les vrais LEGO


class MosaicBuilder:
    """
    Convertit une image en mosaïque LEGO.

    Exemple :
        builder = MosaicBuilder()
        result = builder.build("photo.jpg", width=48, height=48)
        result["preview_image"].save("preview.png")
    """

    def __init__(self, exclude_trans: bool = True):
        self.engine = LegoColorEngine(exclude_trans=exclude_trans)

    # ------------------------------------------------------------------
    # API principale
    # ------------------------------------------------------------------

    def build(
        self,
        image_source,           # chemin str/Path ou objet PIL.Image
        width: int = 48,
        height: int = 48,
        add_frame: bool = True,
        frame_thickness: int = 4,  # en tenons
    ) -> dict:
        """
        Construit la mosaïque et retourne un dict avec :
          - mosaic_rgb   : ndarray (H, W, 3) des couleurs LEGO
          - color_ids    : ndarray (H, W) des IDs couleur Rebrickable
          - preview_image: PIL.Image avec rendu en haute résolution
          - parts_list   : dict {nom_couleur: quantité}
          - dimensions   : dict avec infos physiques
        """
        src = self._load_image(image_source)
        resized = self._smart_resize(src, width, height)
        mosaic_rgb, color_ids = self.engine.map_image_with_ids(resized)

        parts_list = self.engine.count_colors(color_ids)
        total_studs = width * height

        preview = self._render_preview(mosaic_rgb, stud_px=16, add_frame=add_frame,
                                       frame_thickness=frame_thickness)

        return {
            "mosaic_rgb":    mosaic_rgb,
            "color_ids":     color_ids,
            "preview_image": preview,
            "parts_list":    parts_list,
            "dimensions": {
                "studs_w":      width,
                "studs_h":      height,
                "physical_mm_w": width  * STUD_MM,
                "physical_mm_h": height * STUD_MM,
                "total_studs":  total_studs,
                "num_colors":   len(parts_list),
            },
        }

    # ------------------------------------------------------------------
    # Chargement & resize
    # ------------------------------------------------------------------

    def _load_image(self, source) -> np.ndarray:
        if isinstance(source, (str, Path)):
            img = Image.open(source).convert("RGB")
        elif isinstance(source, Image.Image):
            img = source.convert("RGB")
        else:
            img = Image.open(source).convert("RGB")   # file-like
        return np.array(img)

    def _smart_resize(self, img_array: np.ndarray, w: int, h: int) -> np.ndarray:
        """
        Recadre intelligemment (crop centré sur le ratio cible) puis redimensionne.
        """
        H, W, _ = img_array.shape
        target_ratio = w / h
        src_ratio = W / H

        if src_ratio > target_ratio:
            # Image trop large → crop horizontal centré
            new_w = int(H * target_ratio)
            start = (W - new_w) // 2
            img_array = img_array[:, start:start + new_w]
        elif src_ratio < target_ratio:
            # Image trop haute → crop vertical centré
            new_h = int(W / target_ratio)
            start = (H - new_h) // 2
            img_array = img_array[start:start + new_h, :]

        pil = Image.fromarray(img_array).resize((w, h), Image.LANCZOS)
        return np.array(pil)

    # ------------------------------------------------------------------
    # Rendu aperçu
    # ------------------------------------------------------------------

    def _render_preview(
        self,
        mosaic_rgb: np.ndarray,
        stud_px: int = 16,
        add_frame: bool = True,
        frame_thickness: int = 4,
    ) -> Image.Image:
        """
        Rend un aperçu haute résolution de la mosaïque LEGO.
        Chaque tenon est un carré `stud_px × stud_px` avec un cercle central
        simulant le plot LEGO.
        """
        H, W, _ = mosaic_rgb.shape
        frame_px = frame_thickness * stud_px if add_frame else 0

        canvas_w = W * stud_px + 2 * frame_px
        canvas_h = H * stud_px + 2 * frame_px

        img = Image.new("RGB", (canvas_w, canvas_h), (20, 20, 20))
        draw = ImageDraw.Draw(img)

        # Cadre noir
        if add_frame:
            draw.rectangle([0, 0, canvas_w - 1, canvas_h - 1], fill=(15, 15, 15))

        stud_r = max(1, int(stud_px * 0.28))   # rayon du cercle du plot

        for y in range(H):
            for x in range(W):
                r, g, b = mosaic_rgb[y, x]
                px = frame_px + x * stud_px
                py = frame_px + y * stud_px

                # Fond de la brique
                draw.rectangle(
                    [px + 1, py + 1, px + stud_px - 2, py + stud_px - 2],
                    fill=(int(r), int(g), int(b)),
                )

                # Plot / tenon (cercle légèrement plus clair)
                cx = px + stud_px // 2
                cy = py + stud_px // 2
                highlight = (
                    min(255, int(r * 1.25)),
                    min(255, int(g * 1.25)),
                    min(255, int(b * 1.25)),
                )
                draw.ellipse(
                    [cx - stud_r, cy - stud_r, cx + stud_r, cy + stud_r],
                    fill=highlight,
                    outline=(max(0, int(r * 0.8)), max(0, int(g * 0.8)), max(0, int(b * 0.8))),
                )

        return img

    # ------------------------------------------------------------------
    # Export liste de pièces texte
    # ------------------------------------------------------------------

    def parts_list_text(self, parts_list: dict, dimensions: dict) -> str:
        lines = [
            "=" * 50,
            "  LISTE DE PIÈCES LEGO",
            "=" * 50,
            f"  Dimensions : {dimensions['studs_w']} x {dimensions['studs_h']} tenons",
            f"  Soit       : {dimensions['physical_mm_w']} x {dimensions['physical_mm_h']} mm",
            f"  Total      : {dimensions['total_studs']} pièces 1x1",
            f"  Couleurs   : {dimensions['num_colors']}",
            "=" * 50,
            "",
        ]
        for name, qty in parts_list.items():
            bar = "█" * min(30, qty // max(1, dimensions["total_studs"] // 30))
            lines.append(f"  {qty:>5}x  {name:<30} {bar}")
        lines.append("")
        return "\n".join(lines)
