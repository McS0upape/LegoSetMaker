"""
Application Streamlit — Générateur de tableaux LEGO Art
Lance avec : python -m streamlit run app.py
"""

import io
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from PIL import Image

from mosaic_builder import MosaicBuilder, PRESET_SIZES
from piece_optimizer import PieceOptimizer
from building_plan import BuildingPlan

# ── Config page ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Générateur LEGO Art",
    page_icon="🧱",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🧱 Générateur de tableau LEGO Art")
st.markdown("Transforme n'importe quelle image en mosaïque LEGO avec optimisation des pièces et plan de montage.")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Paramètres")

    uploaded = st.file_uploader(
        "Image source", type=["jpg", "jpeg", "png", "webp", "bmp"],
    )

    preset_label = st.selectbox("Taille du tableau", list(PRESET_SIZES.keys()))
    if PRESET_SIZES[preset_label] is None:
        c1, c2 = st.columns(2)
        mosaic_w = int(c1.number_input("Largeur (tenons)", 8, 256, 48, step=8))
        mosaic_h = int(c2.number_input("Hauteur (tenons)", 8, 256, 48, step=8))
    else:
        mosaic_w, mosaic_h = PRESET_SIZES[preset_label]

    add_frame     = st.checkbox("Cadre noir", value=True)
    exclude_trans = st.checkbox("Exclure pièces transparentes", value=True)

    st.markdown("---")
    st.markdown(f"**Résolution :** {mosaic_w} × {mosaic_h} tenons")
    st.markdown(f"**Physique :** {mosaic_w*8/10:.0f} × {mosaic_h*8/10:.0f} cm")
    st.markdown(f"**Max pièces 1×1 :** {mosaic_w * mosaic_h:,}")

    run_btn = st.button("Générer la mosaïque", type="primary", use_container_width=True)

# ── Helpers cachés ────────────────────────────────────────────────────────────

@st.cache_resource
def get_builder(excl: bool) -> MosaicBuilder:
    return MosaicBuilder(exclude_trans=excl)


def build_3d_figure(mosaic_rgb: np.ndarray) -> go.Figure:
    H, W, _ = mosaic_rgb.shape
    xs, ys, plate_col, stud_col = [], [], [], []

    for y in range(H):
        for x in range(W):
            r, g, b = int(mosaic_rgb[y, x, 0]), int(mosaic_rgb[y, x, 1]), int(mosaic_rgb[y, x, 2])
            xs.append(x)
            ys.append(H - 1 - y)
            plate_col.append(f"rgb({r},{g},{b})")
            stud_col.append(f"rgb({min(255,int(r*1.25))},{min(255,int(g*1.25))},{min(255,int(b*1.25))})")

    fig = go.Figure(data=[
        go.Scatter3d(x=xs, y=ys, z=[0]*len(xs), mode="markers",
                     marker=dict(size=9, color=plate_col, symbol="square", line=dict(width=0)),
                     hovertemplate="(%{x}, %{y})<extra></extra>"),
        go.Scatter3d(x=xs, y=ys, z=[0.45]*len(xs), mode="markers",
                     marker=dict(size=4, color=stud_col, symbol="circle", line=dict(width=0)),
                     hoverinfo="skip"),
    ])
    fig.update_layout(
        scene=dict(
            xaxis=dict(showticklabels=False, showgrid=False, zeroline=False, range=[-1, W+1]),
            yaxis=dict(showticklabels=False, showgrid=False, zeroline=False, range=[-1, H+1]),
            zaxis=dict(showticklabels=False, showgrid=False, zeroline=False, range=[-0.5, 2]),
            bgcolor="#111", camera=dict(eye=dict(x=0, y=-0.05, z=1.7)),
            aspectmode="manual",
            aspectratio=dict(x=W/max(W,H), y=H/max(W,H), z=0.07),
        ),
        paper_bgcolor="#111", margin=dict(l=0,r=0,t=0,b=0),
        showlegend=False, height=620,
    )
    return fig


# ── Main ──────────────────────────────────────────────────────────────────────

if not uploaded:
    st.info("Charge une image dans la barre latérale pour commencer.")
    st.markdown("""
    ### Fonctionnalités disponibles
    | Etape | Description |
    |---|---|
    | **Aperçu 2D** | Rendu haute résolution avec tenons simulés |
    | **Rendu 3D** | Vue interactive pivotable |
    | **Comparaison** | Original vs mosaïque côte à côte |
    | **Optimisation pièces** | Remplace les 1×1 par des formats plus grands |
    | **Plan de montage** | Instructions ligne par ligne |
    | **Exports** | PNG, TXT, XML BrickLink |
    """)
    st.stop()

src_img = Image.open(uploaded).convert("RGB")

# Génération
if run_btn:
    with st.spinner("Calcul de la mosaïque..."):
        builder = get_builder(exclude_trans)
        result  = builder.build(src_img, width=mosaic_w, height=mosaic_h, add_frame=add_frame)
        st.session_state.update({"result": result, "src_img": src_img,
                                  "optimized": None, "plan": None})

if "result" not in st.session_state:
    st.info("Paramètre une taille puis clique sur **Générer la mosaïque**.")
    st.stop()

result = st.session_state["result"]
dims   = result["dimensions"]

# Métriques
m1, m2, m3, m4 = st.columns(4)
m1.metric("Tenons",      f"{dims['studs_w']} × {dims['studs_h']}")
m2.metric("Dimensions",  f"{dims['physical_mm_w']/10:.0f} × {dims['physical_mm_h']/10:.0f} cm")
m3.metric("Pièces 1×1",  f"{dims['total_studs']:,}")
m4.metric("Couleurs",    dims["num_colors"])

st.markdown("---")

# Onglets
tabs = st.tabs(["Aperçu 2D", "Rendu 3D", "Comparaison",
                "Optimisation pièces", "Plan de montage", "Exports"])

# ── Onglet 1 : Aperçu 2D ──────────────────────────────────────────────────────
with tabs[0]:
    st.subheader("Aperçu du tableau LEGO")
    preview = result["preview_image"]
    pw, ph  = preview.size
    if pw > 900:
        preview = preview.resize((900, int(ph * 900 / pw)), Image.NEAREST)
    st.image(preview, use_container_width=False)

    buf = io.BytesIO()
    result["preview_image"].save(buf, format="PNG")
    st.download_button("Télécharger (PNG)", buf.getvalue(),
                       "lego_preview.png", "image/png")

# ── Onglet 2 : Rendu 3D ───────────────────────────────────────────────────────
with tabs[1]:
    st.subheader("Rendu 3D interactif")
    st.caption("Clic + glisser pour pivoter · Scroll pour zoomer")

    rgb3d = result["mosaic_rgb"]
    if dims["studs_w"] > 64 or dims["studs_h"] > 64:
        st.warning("Mosaïque grande — rendu 3D limité à 64×64 pour la fluidité.")
        rgb3d = np.array(Image.fromarray(rgb3d).resize((64, 64), Image.NEAREST))

    st.plotly_chart(build_3d_figure(rgb3d), use_container_width=True)

# ── Onglet 3 : Comparaison ────────────────────────────────────────────────────
with tabs[2]:
    st.subheader("Original vs Mosaïque LEGO")
    col_a, col_b = st.columns(2)
    with col_a:
        st.caption("Image originale")
        st.image(st.session_state["src_img"], use_container_width=True)
    with col_b:
        st.caption("Mosaïque LEGO")
        mosaic_pil = Image.fromarray(result["mosaic_rgb"]).resize(
            (max(200, dims["studs_w"]*8), max(200, dims["studs_h"]*8)), Image.NEAREST
        )
        st.image(mosaic_pil, use_container_width=True)

# ── Onglet 4 : Optimisation pièces ───────────────────────────────────────────
with tabs[3]:
    st.subheader("Optimisation des pièces")
    st.markdown(
        "Remplace les 1×1 plates par les plus grandes pièces disponibles "
        "(1×2, 1×4, 2×2, 2×4...) en conservant les couleurs. "
        "Réduit le nombre de pièces et le coût total."
    )

    if st.button("Lancer l'optimisation", type="primary"):
        with st.spinner("Optimisation en cours..."):
            builder  = get_builder(exclude_trans)
            optimizer = PieceOptimizer(builder.engine)
            pieces   = optimizer.optimize(result["color_ids"])
            stats    = optimizer.stats(pieces)
            opt_img  = optimizer.render_optimized_grid(
                pieces, dims["studs_h"], dims["studs_w"],
                stud_px=16, add_frame=add_frame,
            )
            st.session_state["optimized"] = {"pieces": pieces, "stats": stats, "img": opt_img}

    if st.session_state.get("optimized"):
        opt = st.session_state["optimized"]
        stats = opt["stats"]

        # Métriques optimisation
        oa, ob, oc, od = st.columns(4)
        oa.metric("Pièces avant",   f"{stats['total_studs']:,}")
        ob.metric("Pièces après",   f"{stats['total_pieces']:,}")
        oc.metric("Réduction",      f"{stats['reduction_pct']}%",
                  delta=f"-{stats['total_studs']-stats['total_pieces']:,}",
                  delta_color="inverse")
        od.metric("Types utilisés", len(stats["by_type"]))

        st.markdown("---")
        col_prev, col_opt = st.columns(2)

        with col_prev:
            st.caption("Avant (tout en 1×1)")
            pil_before = Image.fromarray(result["mosaic_rgb"]).resize(
                (dims["studs_w"]*8, dims["studs_h"]*8), Image.NEAREST
            )
            st.image(pil_before, use_container_width=True)

        with col_opt:
            st.caption("Après optimisation (limites de pièces visibles)")
            opt_img = opt["img"]
            ow, oh  = opt_img.size
            if ow > 700:
                opt_img = opt_img.resize((700, int(oh*700/ow)), Image.NEAREST)
            st.image(opt_img, use_container_width=True)

        st.markdown("#### Répartition par type de pièce")
        type_df = pd.DataFrame([
            {"Type": t, "Quantité": q}
            for t, q in stats["by_type"].items()
        ])
        fig_bar = px.bar(type_df, x="Type", y="Quantité",
                         color="Quantité", color_continuous_scale="Oranges")
        fig_bar.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                               plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_bar, use_container_width=True)

        st.markdown("#### Détail par couleur")
        rows = []
        for color, info in stats["by_color"].items():
            for ptype, qty in info["pieces"].items():
                rows.append({
                    "Couleur": color,
                    "Type": ptype,
                    "Quantité": qty,
                    "Hex": f"#{info['hex']}",
                })
        color_df = pd.DataFrame(rows)
        st.dataframe(color_df, use_container_width=True, hide_index=True)

# ── Onglet 5 : Plan de montage ────────────────────────────────────────────────
with tabs[4]:
    st.subheader("Plan de montage — ligne par ligne")

    if not st.session_state.get("optimized"):
        st.info("Lance d'abord l'optimisation des pièces (onglet précédent).")
    else:
        if st.button("Générer le plan de montage", type="primary"):
            with st.spinner("Génération du plan..."):
                opt     = st.session_state["optimized"]
                planner = BuildingPlan(stud_px=18)
                steps   = planner.generate(
                    opt["pieces"], dims["studs_h"], dims["studs_w"],
                    add_frame=add_frame,
                )
                st.session_state["plan"] = {"steps": steps, "planner": planner}

        if st.session_state.get("plan"):
            plan    = st.session_state["plan"]
            steps   = plan["steps"]
            planner = plan["planner"]

            total_rows = dims["studs_h"]
            st.markdown(f"**{total_rows} lignes** — navigue avec le curseur ci-dessous.")

            step_idx = st.slider(
                "Ligne à afficher", 1, total_rows, 1,
                help="Déplace le curseur pour avancer dans le montage"
            ) - 1

            step = steps[step_idx]

            info_col, img_col = st.columns([1, 2])
            with info_col:
                st.markdown(f"### Ligne {step.row + 1} / {total_rows}")
                if step.pieces:
                    st.markdown("**Pièces à poser :**")
                    from collections import Counter
                    counts: Counter = Counter()
                    for p in step.pieces:
                        counts[(p.label, p.color_name, p.color_hex)] += 1
                    for (label, cname, chex), qty in sorted(counts.items()):
                        r = int(chex[0:2], 16)
                        g = int(chex[2:4], 16)
                        b = int(chex[4:6], 16)
                        lum = 0.299*r + 0.587*g + 0.114*b
                        txt_color = "#000" if lum > 128 else "#fff"
                        st.markdown(
                            f'<span style="background:#{chex};color:{txt_color};'
                            f'padding:3px 10px;border-radius:4px;'
                            f'font-weight:bold;display:inline-block;margin:2px">'
                            f'{qty}× {label} — {cname}</span>',
                            unsafe_allow_html=True,
                        )
                else:
                    st.markdown("*Aucune pièce sur cette ligne.*")

            with img_col:
                step_img = step.cumulative_image
                sw, sh   = step_img.size
                if sw > 650:
                    step_img = step_img.resize((650, int(sh*650/sw)), Image.NEAREST)
                st.image(step_img, use_container_width=False)

# ── Onglet 6 : Exports ────────────────────────────────────────────────────────
with tabs[5]:
    st.subheader("Exports")

    col_e1, col_e2 = st.columns(2)

    with col_e1:
        st.markdown("#### Aperçu PNG")
        buf = io.BytesIO()
        result["preview_image"].save(buf, format="PNG")
        st.download_button("Télécharger aperçu (PNG)", buf.getvalue(),
                           "lego_preview.png", "image/png",
                           use_container_width=True)

        st.markdown("#### Liste de pièces 1×1 (TXT)")
        builder_exp = get_builder(exclude_trans)
        txt = builder_exp.parts_list_text(result["parts_list"], result["dimensions"])
        st.download_button("Télécharger liste (TXT)", txt,
                           "lego_parts_1x1.txt", "text/plain",
                           use_container_width=True)

    with col_e2:
        if st.session_state.get("optimized"):
            opt = st.session_state["optimized"]

            st.markdown("#### BrickLink XML (Want List)")
            builder_exp2 = get_builder(exclude_trans)
            optimizer_exp = PieceOptimizer(builder_exp2.engine)
            xml = optimizer_exp.to_bricklink_xml(opt["pieces"])
            st.download_button("Télécharger BrickLink XML", xml,
                               "lego_wantlist.xml", "application/xml",
                               use_container_width=True)

            st.markdown("#### Aperçu optimisé (PNG)")
            buf2 = io.BytesIO()
            opt["img"].save(buf2, format="PNG")
            st.download_button("Télécharger aperçu optimisé (PNG)", buf2.getvalue(),
                               "lego_optimized.png", "image/png",
                               use_container_width=True)

            if st.session_state.get("plan"):
                st.markdown("#### Plan de montage (HTML)")
                planner_exp = st.session_state["plan"]["planner"]
                html = planner_exp.to_html(
                    st.session_state["plan"]["steps"],
                    title="Plan de montage LEGO"
                )
                st.download_button("Télécharger plan (HTML)", html,
                                   "lego_building_plan.html", "text/html",
                                   use_container_width=True)
        else:
            st.info("Lance l'optimisation pour débloquer les exports BrickLink et HTML.")
