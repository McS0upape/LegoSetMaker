"""
Optimiseur de pièces LEGO.
Remplace la grille de 1×1 plates par les plus grandes pièces disponibles
pour chaque zone de couleur uniforme, réduisant le nombre total de pièces.

Algorithme : balayage ligne par ligne, gauche → droite.
Pour chaque cellule non couverte, on tente d'étendre horizontalement
puis verticalement et on place la plus grande pièce standard qui tient.
"""

import numpy as np
from dataclasses import dataclass


# Pièces standard LEGO plates disponibles (w × h en tenons)
# Triées par aire décroissante pour un greedy efficace
STANDARD_PIECES = [
    (4, 4), (6, 2), (4, 2), (3, 2), (2, 4), (2, 3), (2, 2),
    (8, 1), (6, 1), (4, 1), (3, 1), (2, 1),
    (1, 8), (1, 6), (1, 4), (1, 3), (1, 2),
    (1, 1),
]
# Trie par aire décroissante
STANDARD_PIECES = sorted(STANDARD_PIECES, key=lambda p: p[0] * p[1], reverse=True)


@dataclass
class PlacedPiece:
    color_id: int
    color_name: str
    color_hex: str
    x: int        # colonne (tenon gauche)
    y: int        # ligne   (tenon haut)
    w: int        # largeur en tenons
    h: int        # hauteur en tenons

    @property
    def area(self) -> int:
        return self.w * self.h

    @property
    def label(self) -> str:
        if self.w >= self.h:
            return f"{self.h}×{self.w}"
        return f"{self.w}×{self.h}"


class PieceOptimizer:
    """
    Prend une grille d'IDs couleur (H, W) et retourne une liste de PlacedPiece
    optimisée pour minimiser le nombre total de pièces.
    """

    def __init__(self, color_engine):
        self.engine = color_engine

    def optimize(self, color_ids: np.ndarray) -> list[PlacedPiece]:
        """
        Retourne la liste des pièces placées pour couvrir toute la grille.
        """
        H, W = color_ids.shape
        covered = np.zeros((H, W), dtype=bool)
        pieces: list[PlacedPiece] = []

        for y in range(H):
            for x in range(W):
                if covered[y, x]:
                    continue

                color_id = int(color_ids[y, x])
                best = self._best_piece(color_ids, covered, y, x, color_id)

                pw, ph = best
                color_info = self.engine.color_by_id(color_id) or {
                    "name": f"Color {color_id}", "hex": "888888"
                }

                pieces.append(PlacedPiece(
                    color_id=color_id,
                    color_name=color_info["name"],
                    color_hex=color_info["hex"],
                    x=x, y=y, w=pw, h=ph,
                ))
                covered[y:y+ph, x:x+pw] = True

        return pieces

    def _best_piece(
        self,
        color_ids: np.ndarray,
        covered: np.ndarray,
        y: int, x: int,
        color_id: int,
    ) -> tuple[int, int]:
        """Trouve la plus grande pièce standard qui tient à (y, x)."""
        H, W = color_ids.shape

        for pw, ph in STANDARD_PIECES:
            # Vérification des bornes
            if x + pw > W or y + ph > H:
                continue
            # Zone doit être unicolore et non couverte
            zone_ids = color_ids[y:y+ph, x:x+pw]
            zone_cov = covered[y:y+ph, x:x+pw]
            if np.all(zone_ids == color_id) and not np.any(zone_cov):
                return pw, ph

        return 1, 1  # fallback 1×1

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats(self, pieces: list[PlacedPiece]) -> dict:
        """Résumé des pièces : compte par type et par couleur."""
        by_type: dict[str, int] = {}
        by_color: dict[str, dict] = {}
        total_before = sum(p.area for p in pieces)

        for p in pieces:
            label = p.label
            by_type[label] = by_type.get(label, 0) + 1

            if p.color_name not in by_color:
                by_color[p.color_name] = {"hex": p.color_hex, "total": 0, "pieces": {}}
            by_color[p.color_name]["total"] += 1
            by_color[p.color_name]["pieces"][label] = (
                by_color[p.color_name]["pieces"].get(label, 0) + 1
            )

        return {
            "total_pieces": len(pieces),
            "total_studs":  total_before,
            "reduction_pct": round(100 * (1 - len(pieces) / total_before), 1),
            "by_type":  dict(sorted(by_type.items(), key=lambda x: -x[1])),
            "by_color": dict(sorted(by_color.items(),
                                    key=lambda x: -x[1]["total"])),
        }

    # ------------------------------------------------------------------
    # Rendu visuel de la grille optimisée
    # ------------------------------------------------------------------

    def render_optimized_grid(
        self,
        pieces: list[PlacedPiece],
        grid_h: int,
        grid_w: int,
        stud_px: int = 16,
        add_frame: bool = True,
        frame_thickness: int = 4,
    ):
        """
        Retourne une PIL.Image montrant les pièces optimisées avec leurs contours.
        """
        from PIL import Image, ImageDraw

        frame_px = frame_thickness * stud_px if add_frame else 0
        canvas_w = grid_w * stud_px + 2 * frame_px
        canvas_h = grid_h * stud_px + 2 * frame_px

        img = Image.new("RGB", (canvas_w, canvas_h), (15, 15, 15))
        draw = ImageDraw.Draw(img)

        for p in pieces:
            r = int(p.color_hex[0:2], 16)
            g = int(p.color_hex[2:4], 16)
            b = int(p.color_hex[4:6], 16)

            px0 = frame_px + p.x * stud_px
            py0 = frame_px + p.y * stud_px
            px1 = px0 + p.w * stud_px - 1
            py1 = py0 + p.h * stud_px - 1

            # Corps de la pièce
            draw.rectangle([px0+1, py0+1, px1-1, py1-1], fill=(r, g, b))

            # Contour noir pour visualiser les limites
            draw.rectangle([px0, py0, px1, py1], outline=(0, 0, 0), width=1)

            # Tenons (un par cellule de tenon)
            stud_r = max(1, int(stud_px * 0.28))
            hr = min(255, int(r * 1.25))
            hg = min(255, int(g * 1.25))
            hb = min(255, int(b * 1.25))
            dr = max(0, int(r * 0.75))
            dg = max(0, int(g * 0.75))
            db = max(0, int(b * 0.75))

            for dy in range(p.h):
                for dx in range(p.w):
                    cx = px0 + dx * stud_px + stud_px // 2
                    cy = py0 + dy * stud_px + stud_px // 2
                    draw.ellipse(
                        [cx-stud_r, cy-stud_r, cx+stud_r, cy+stud_r],
                        fill=(hr, hg, hb), outline=(dr, dg, db),
                    )

        return img

    # ------------------------------------------------------------------
    # Export BrickLink XML
    # ------------------------------------------------------------------

    def to_bricklink_xml(self, pieces: list[PlacedPiece]) -> str:
        """
        Génère un fichier XML importable dans BrickLink Want List.
        Utilise le part number standard des plaques LEGO.
        """
        # Mapping taille → part number BrickLink (plates les plus communes)
        PART_NUMBERS = {
            "1×1": "3024",
            "1×2": "3023",
            "1×3": "3623",
            "1×4": "3710",
            "1×6": "3666",
            "1×8": "3460",
            "2×2": "3068b",
            "2×3": "3021",
            "2×4": "3020",
            "2×6": "3795",
            "4×4": "91405",
        }

        # Agréger par (couleur BL, taille)
        from collections import defaultdict
        agg: dict[tuple, int] = defaultdict(int)
        for p in pieces:
            key = (p.color_id, p.label)
            agg[key] += 1

        lines = ['<?xml version="1.0" encoding="UTF-8"?>', "<INVENTORY>"]
        for (color_id, label), qty in sorted(agg.items()):
            part_no = PART_NUMBERS.get(label, "3024")  # fallback 1×1
            lines += [
                "  <ITEM>",
                "    <ITEMTYPE>P</ITEMTYPE>",
                f"    <ITEMID>{part_no}</ITEMID>",
                f"    <COLOR>{color_id}</COLOR>",
                f"    <MINQTY>{qty}</MINQTY>",
                "    <CONDITION>N</CONDITION>",
                "  </ITEM>",
            ]
        lines.append("</INVENTORY>")
        return "\n".join(lines)
