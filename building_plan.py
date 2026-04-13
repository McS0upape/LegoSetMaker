"""
Plan de montage LEGO.
Génère des instructions étape par étape depuis la liste de pièces optimisées.
Produit :
  - Un dict de steps indexé par ligne (row)
  - Une image d'instruction par ligne (aperçu partiel)
  - Un export HTML autonome
"""

import io
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from dataclasses import dataclass
from piece_optimizer import PlacedPiece


@dataclass
class BuildStep:
    row: int                        # Numéro de ligne (0-indexed)
    pieces: list[PlacedPiece]       # Pièces à poser sur cette ligne
    cumulative_image: Image.Image   # Aperçu cumulatif jusqu'à cette ligne


class BuildingPlan:
    """
    Transforme une liste de PlacedPiece en plan de montage ligne par ligne.
    """

    def __init__(self, stud_px: int = 20):
        self.stud_px = stud_px

    # ------------------------------------------------------------------
    # Génération des étapes
    # ------------------------------------------------------------------

    def generate(
        self,
        pieces: list[PlacedPiece],
        grid_h: int,
        grid_w: int,
        add_frame: bool = True,
        frame_thickness: int = 4,
    ) -> list[BuildStep]:
        """
        Retourne une liste de BuildStep, une par ligne de tenons.
        """
        # Grouper les pièces par ligne de départ
        rows: dict[int, list[PlacedPiece]] = {r: [] for r in range(grid_h)}
        for p in pieces:
            rows[p.y].append(p)

        steps = []
        placed_so_far: list[PlacedPiece] = []

        for row_idx in range(grid_h):
            row_pieces = rows[row_idx]
            placed_so_far.extend(row_pieces)

            img = self._render_step(
                placed_so_far, row_idx, grid_h, grid_w,
                add_frame, frame_thickness,
            )
            steps.append(BuildStep(
                row=row_idx,
                pieces=row_pieces,
                cumulative_image=img,
            ))

        return steps

    # ------------------------------------------------------------------
    # Rendu d'une étape
    # ------------------------------------------------------------------

    def _render_step(
        self,
        placed: list[PlacedPiece],
        current_row: int,
        grid_h: int,
        grid_w: int,
        add_frame: bool,
        frame_thickness: int,
    ) -> Image.Image:
        s = self.stud_px
        frame_px = frame_thickness * s if add_frame else 0

        # Hauteur + header
        header_h = 36
        canvas_w = grid_w * s + 2 * frame_px
        canvas_h = grid_h * s + 2 * frame_px + header_h

        img = Image.new("RGB", (canvas_w, canvas_h), (30, 30, 30))
        draw = ImageDraw.Draw(img)

        # Fond grille (cases vides)
        for y in range(grid_h):
            for x in range(grid_w):
                px = frame_px + x * s
                py = frame_px + y * s + header_h
                draw.rectangle(
                    [px+1, py+1, px+s-2, py+s-2],
                    fill=(50, 50, 50),
                    outline=(40, 40, 40),
                )

        # Ligne courante surlignée
        hy = frame_px + current_row * s + header_h
        draw.rectangle(
            [frame_px, hy, frame_px + grid_w * s, hy + s],
            outline=(255, 220, 0), width=2,
        )

        # Pièces placées
        stud_r = max(1, int(s * 0.26))
        for p in placed:
            r = int(p.color_hex[0:2], 16)
            g = int(p.color_hex[2:4], 16)
            b = int(p.color_hex[4:6], 16)

            # Assombrir les lignes passées
            if p.y < current_row:
                r = max(0, int(r * 0.6))
                g = max(0, int(g * 0.6))
                b = max(0, int(b * 0.6))

            px0 = frame_px + p.x * s
            py0 = frame_px + p.y * s + header_h
            px1 = px0 + p.w * s - 1
            py1 = py0 + p.h * s - 1

            draw.rectangle([px0+1, py0+1, px1-1, py1-1], fill=(r, g, b))
            draw.rectangle([px0, py0, px1, py1], outline=(0,0,0), width=1)

            # Tenons
            hr = min(255, int(r * 1.3))
            hg = min(255, int(g * 1.3))
            hb = min(255, int(b * 1.3))
            for dy in range(p.h):
                for dx in range(p.w):
                    cx = px0 + dx * s + s // 2
                    cy = py0 + dy * s + s // 2
                    draw.ellipse(
                        [cx-stud_r, cy-stud_r, cx+stud_r, cy+stud_r],
                        fill=(hr, hg, hb),
                    )

        # Header : numéro de ligne + nb de pièces
        row_pieces = [p for p in placed if p.y == current_row]
        header_txt = (
            f"Ligne {current_row + 1}/{grid_h}  —  "
            f"{len(row_pieces)} pièce(s) cette ligne"
        )
        draw.text((10, 10), header_txt, fill=(255, 255, 255))

        # Numéros de colonnes
        for x in range(0, grid_w, 4):
            draw.text(
                (frame_px + x * s + 2, frame_px + header_h - 14),
                str(x + 1), fill=(150, 150, 150),
            )

        return img

    # ------------------------------------------------------------------
    # Export HTML
    # ------------------------------------------------------------------

    def to_html(self, steps: list[BuildStep], title: str = "Plan de montage LEGO") -> str:
        import base64

        def img_to_b64(img: Image.Image) -> str:
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode()

        rows_html = []
        for step in steps:
            pieces_html = "".join(
                f'<span class="piece" style="background:#{p.color_hex}">'
                f'{p.label}</span>'
                for p in step.pieces
            )
            b64 = img_to_b64(step.cumulative_image)
            rows_html.append(f"""
            <div class="step">
              <h3>Ligne {step.row + 1}</h3>
              <div class="pieces">{pieces_html if pieces_html else "<em>Aucune pièce</em>"}</div>
              <img src="data:image/png;base64,{b64}" />
            </div>
            """)

        return f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<title>{title}</title>
<style>
  body {{ font-family: Arial, sans-serif; background:#1a1a1a; color:#eee; margin:0; padding:20px; }}
  h1   {{ text-align:center; color:#FFD700; }}
  .step{{ margin:30px auto; max-width:900px; background:#2a2a2a;
          border-radius:8px; padding:20px; }}
  .step h3  {{ margin:0 0 10px; color:#FFD700; }}
  .pieces   {{ margin-bottom:12px; display:flex; flex-wrap:wrap; gap:6px; }}
  .piece    {{ padding:4px 10px; border-radius:4px; font-size:13px;
               font-weight:bold; color:#fff; text-shadow:0 1px 2px #000; }}
  img       {{ max-width:100%; border-radius:4px; display:block; margin:0 auto; }}
</style>
</head>
<body>
<h1>{title}</h1>
{"".join(rows_html)}
</body>
</html>"""

    # ------------------------------------------------------------------
    # Résumé texte par ligne
    # ------------------------------------------------------------------

    def summary_text(self, steps: list[BuildStep]) -> str:
        lines = ["=" * 55, "  PLAN DE MONTAGE — LIGNE PAR LIGNE", "=" * 55, ""]
        for step in steps:
            if not step.pieces:
                continue
            lines.append(f"  Ligne {step.row+1:>3} :")
            from collections import Counter
            counts: Counter = Counter()
            for p in step.pieces:
                counts[(p.label, p.color_name)] += 1
            for (label, color), qty in sorted(counts.items()):
                lines.append(f"           {qty}×  {label}  {color}")
            lines.append("")
        return "\n".join(lines)
