import base64
import logging
import warnings
from pathlib import Path

import altair as alt
import lightning.pytorch as pl
import numpy as np
import pandas as pd
import streamlit as st
import torch
from chemprop import data, featurizers, models
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

warnings.filterwarnings("ignore")
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
APP_TITLE = "Thermodynamic Descriptor Predictor for Antioxidant Reactivity"
DOI_URL = "https://doi.org/10.1002/qua.70270"
REPO_URL = "https://github.com/omarvino/antioxidant"

CKPT_DIR = Path(__file__).parent / "checkpoints"
CKPTS = {
    "IP": "ip_model_cpu.ckpt",
    "BDE_mol": "bde_mol_model_cpu.ckpt",
    "PA_mol": "pa_mol_model_cpu.ckpt",
    "BDE_site": "bde_site_model_cpu.ckpt",
    "PA_site": "pa_site_model_cpu.ckpt",
}

# button label -> (full name, SMILES)
EXAMPLES = {
    "Catechin": ("(+)-Catechin", "Oc1ccc(cc1O)[C@H]3Oc2cc(O)cc(O)c2C[C@@H]3O"),
    "Epicatechin": ("(−)-Epicatechin", "C1[C@H]([C@H](OC2=CC(=CC(=C21)O)O)C3=CC(=C(C=C3)O)O)O"),
    "EGC": ("(−)-Epigallocatechin (EGC)", "C1[C@H]([C@H](OC2=CC(=CC(=C21)O)O)C3=CC(=C(C(=C3)O)O)O)O"),
    "ECG": ("(−)-Epicatechin gallate (ECG)",
            "C1[C@H]([C@H](OC2=CC(=CC(=C21)O)O)C3=CC(=C(C=C3)O)O)OC(=O)C4=CC(=C(C(=C4)O)O)O"),
    "EGCG": ("(−)-Epigallocatechin gallate (EGCG)",
             "C1[C@H]([C@H](OC2=CC(=CC(=C21)O)O)C3=CC(=C(C(=C3)O)O)O)OC(=O)C4=CC(=C(C(=C4)O)O)O"),
}
DEFAULT_SMILES = EXAMPLES["Catechin"][1]

# 2-phenylchromane (flavan) core, present in every molecule of the reference DFT set.
FLAVAN_CORE = Chem.MolFromSmarts("c1ccccc1C1CCc2ccccc2O1")

# Palette (kept in sync with .streamlit/config.toml)
ACCENT = "#0F766E"
ACCENT_SOFT = "#D5ECE8"
INK = "#1B2A2F"
MUTED = "#5F6F74"
NEUTRAL_MARK = "#9AA8AC"
LINE = "#E3E8E6"

BIBTEX = """@article{wong2026flavan3ol,
  author  = {Wong, Z. M. and Koo, Y. S. and Lim, Y. H. and Tay, D. W. P. and Ang, S. J.},
  title   = {High-Throughput Screening of Flavan-3-ol Antioxidants through DFT-Guided Machine Learning},
  journal = {International Journal of Quantum Chemistry},
  year    = {2026},
  volume  = {126},
  number  = {15},
  pages   = {e70270},
  doi     = {10.1002/qua.70270}
}"""

CSS = f"""
<style>
.block-container {{ max-width: 1180px; padding-top: 2.6rem; padding-bottom: 3rem; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}

.hero-eyebrow {{ font-size: .78rem; font-weight: 600; letter-spacing: .09em; text-transform: uppercase;
                 color: {ACCENT}; margin-bottom: .35rem; }}
.hero-title {{ font-size: 2.05rem; line-height: 1.18; font-weight: 700; color: {INK}; margin: 0 0 .55rem 0; }}
.hero-sub {{ font-size: 1.02rem; color: {MUTED}; max-width: 780px; margin-bottom: .9rem; }}
.hero-links a {{ display: inline-block; font-size: .85rem; font-weight: 600; color: {ACCENT}; text-decoration: none;
                 border: 1px solid {ACCENT_SOFT}; background: #fff; border-radius: 999px;
                 padding: .22rem .8rem; margin-right: .45rem; }}
.hero-links a:hover {{ background: {ACCENT_SOFT}; }}

.section-label {{ font-size: .78rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase;
                  color: {MUTED}; margin: 1.5rem 0 .55rem 0; }}

.card {{ background: #fff; border: 1px solid {LINE}; border-radius: 12px; padding: 1.05rem 1.2rem 1.1rem;
         min-height: 9.4rem; box-shadow: 0 1px 2px rgba(27,42,47,.04); }}
.card-top {{ display: flex; justify-content: space-between; align-items: center; gap: .5rem; }}
.card-name {{ font-size: .9rem; font-weight: 600; color: {INK}; }}
.chip {{ font-size: .7rem; font-weight: 600; letter-spacing: .04em; color: {ACCENT}; background: {ACCENT_SOFT};
         border-radius: 999px; padding: .12rem .6rem; white-space: nowrap; }}
.card-value {{ font-size: 2.15rem; font-weight: 700; color: {INK}; line-height: 1.15; margin-top: .5rem;
               font-variant-numeric: tabular-nums; }}
.card-value span {{ font-size: .9rem; font-weight: 500; color: {MUTED}; margin-left: .3rem; }}
.card-note {{ font-size: .86rem; color: {MUTED}; margin-top: .3rem; }}
.card-note b {{ color: {INK}; }}

.card.mech {{ min-height: 13.4rem; margin-bottom: .7rem; }}
.mech-title {{ font-size: .98rem; font-weight: 700; color: {INK}; margin-top: .45rem; }}
.mech-eq {{ font-family: "Source Code Pro", ui-monospace, monospace; font-size: .8rem; color: {INK};
            background: #F4F7F6; border-radius: 6px; padding: .35rem .55rem; margin: .5rem 0 .55rem; }}
.mech-body {{ font-size: .88rem; color: {MUTED}; line-height: 1.5; }}
.mech-body b {{ color: {INK}; }}

.facts {{ display: flex; flex-wrap: wrap; gap: .4rem 1.4rem; margin: .2rem 0 .3rem; }}
.fact {{ font-size: .82rem; color: {MUTED}; }}
.fact b {{ display: block; font-size: .98rem; color: {INK}; font-weight: 600; }}
.mol-name {{ font-size: 1.1rem; font-weight: 700; color: {INK}; margin-bottom: .35rem; }}
.mol-img {{ width: 100%; height: auto; display: block; }}

.callout {{ border-left: 3px solid {ACCENT}; background: {ACCENT_SOFT}55; border-radius: 0 8px 8px 0;
            padding: .65rem .9rem; font-size: .92rem; color: {INK}; margin: .2rem 0 .2rem; }}

div[data-testid="stForm"] {{ border: 1px solid {LINE}; border-radius: 12px; background: #fff;
                             box-shadow: 0 1px 2px rgba(27,42,47,.04); }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 12px; }}
section[data-testid="stSidebar"] blockquote {{ font-size: .9rem; }}
</style>
"""


# ----------------------------------------------------------------------------
# Chemistry helpers (species generation is unchanged from the published app)
# ----------------------------------------------------------------------------
def gen_pa(smi):
    """Deprotonated (anionic) species for every O-H site."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return []
    inputs = []
    for atom in m.GetAtoms():
        if atom.GetSymbol() == "O" and atom.GetTotalNumHs() > 0:
            idx = atom.GetIdx()
            nm = Chem.Mol(m)
            nm.GetAtomWithIdx(idx).SetNumExplicitHs(atom.GetTotalNumHs() - 1)
            nm.GetAtomWithIdx(idx).SetFormalCharge(-1)
            Chem.SanitizeMol(nm)
            inputs.append((idx, Chem.MolToSmiles(nm, isomericSmiles=True, canonical=True)))
    return inputs


def gen_bde(smi):
    """Radical species (H atom removed) for every O-H site."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return []
    inputs = []
    for atom in m.GetAtoms():
        if atom.GetSymbol() == "O" and atom.GetTotalNumHs() > 0:
            idx = atom.GetIdx()
            nm = Chem.RWMol(m)
            a = nm.GetAtomWithIdx(idx)
            a.SetNumExplicitHs(a.GetTotalNumHs() - 1)
            a.SetNoImplicit(True)
            a.SetNumRadicalElectrons(1)
            a.SetFormalCharge(0)
            Chem.SanitizeMol(nm, Chem.SanitizeFlags.SANITIZE_ADJUSTHS)
            inputs.append((idx, Chem.MolToSmiles(nm, isomericSmiles=True, canonical=True)))
    return inputs


def site_kind(mol, idx):
    nbrs = mol.GetAtomWithIdx(idx).GetNeighbors()
    return "Phenolic" if nbrs and nbrs[0].GetIsAromatic() else "Aliphatic"


@st.cache_resource(show_spinner=False)
def load_models():
    cpu = torch.device("cpu")
    return {k: models.MPNN.load_from_checkpoint(CKPT_DIR / f, map_location=cpu) for k, f in CKPTS.items()}


def run_pred(model, smis):
    if not smis:
        return np.array([])
    f = featurizers.SimpleMoleculeMolGraphFeaturizer()
    dps = [data.MoleculeDatapoint.from_smi(s) for s in smis]
    ds = data.MoleculeDataset(dps, featurizer=f)
    dl = data.build_dataloader(ds, shuffle=False, num_workers=0)
    trainer = pl.Trainer(
        logger=False, enable_progress_bar=False, enable_checkpointing=False,
        enable_model_summary=False, accelerator="cpu", devices=1,
    )
    preds = trainer.predict(model, dl)
    return np.concatenate(preds, axis=0).flatten()


@st.cache_data(show_spinner=False, max_entries=256)
def predict(smi):
    """All predictions for one SMILES. Cached, so repeat queries cost nothing."""
    m = load_models()
    bde_in, pa_in = gen_bde(smi), gen_pa(smi)
    bde_site = run_pred(m["BDE_site"], [s for _, s in bde_in])
    pa_site = run_pred(m["PA_site"], [s for _, s in pa_in])
    return {
        "IP": float(run_pred(m["IP"], [smi])[0]),
        "BDE_mol": float(run_pred(m["BDE_mol"], [smi])[0]),
        "PA_mol": float(run_pred(m["PA_mol"], [smi])[0]),
        "BDE_site": {idx: float(v) for (idx, _), v in zip(bde_in, bde_site)},
        "PA_site": {idx: float(v) for (idx, _), v in zip(pa_in, pa_site)},
    }


# ----------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------
def _shade(t):
    """Single-hue ramp as a hex colour: t=0 -> pale, t=1 -> mid accent tint."""
    lo, hi = (0xE4, 0xF2, 0xEF), (0x7C, 0xC7, 0xBC)
    return "#%02X%02X%02X" % tuple(round(lo[i] + (hi[i] - lo[i]) * t) for i in range(3))


def mol_svg(mol, sites, values=None, size=(460, 350)):
    """Structure as SVG. Each O-H site gets a badge showing its site number, or
    its predicted value (darker badge = lower value, the lowest in full accent)."""
    d = rdMolDraw2D.MolDraw2DSVG(*size)
    o = d.drawOptions()
    o.useBWAtomPalette()
    o.clearBackground = False
    o.bondLineWidth = 2
    o.padding = 0.16
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol)
    d.FinishDrawing()

    if values:
        lo, hi = min(values.values()), max(values.values())
        span = (hi - lo) or 1.0
        best = min(values, key=values.get)
    badges = []
    for n, idx in enumerate(sites, 1):
        atom = mol.GetAtomWithIdx(idx)
        po = d.GetDrawCoords(idx)
        nbrs = atom.GetNeighbors()
        pn = d.GetDrawCoords(nbrs[0].GetIdx()) if nbrs else po
        ux, uy = po.x - pn.x, po.y - pn.y
        norm = (ux * ux + uy * uy) ** 0.5 or 1.0
        ux, uy = (ux / norm, uy / norm) if nbrs else (0.0, -1.0)
        if values:
            text, w = f"{values[idx]:.1f}", 44
            fill = ACCENT if idx == best else _shade(1 - (values[idx] - lo) / span)
            ink = "#FFFFFF" if idx == best else INK
        else:
            text, w, fill, ink = str(n), 22, ACCENT, "#FFFFFF"
        reach = 20 + w / 2 * abs(ux) + 11 * abs(uy)  # clear the "OH" label
        cx, cy = po.x + ux * reach, po.y + uy * reach
        badges.append(
            f'<rect x="{cx - w / 2:.1f}" y="{cy - 11:.1f}" width="{w}" height="22" rx="11" fill="{fill}"/>'
            f'<text x="{cx:.1f}" y="{cy + 4.5:.1f}" text-anchor="middle" font-family="sans-serif" '
            f'font-size="13" font-weight="600" fill="{ink}">{text}</text>'
        )
    svg = d.GetDrawingText().replace("</svg>", "".join(badges) + "</svg>")
    b64 = base64.b64encode(svg.encode()).decode()
    return f'<img class="mol-img" alt="Molecular structure" src="data:image/svg+xml;base64,{b64}"/>'


def site_chart(df, col):
    """Dot plot of one site-specific descriptor; the lowest site is emphasised."""
    lo, hi = df[col].min(), df[col].max()
    pad = max((hi - lo) * 0.18, 1.0)
    base = alt.Chart(df).encode(
        y=alt.Y("Site:N", sort=df["Site"].tolist(), title=None,
                axis=alt.Axis(labelFontSize=13, labelColor=INK, ticks=False, domain=False,
                              grid=True, gridColor=LINE, labelPadding=10)),
        x=alt.X(f"{col}:Q", title=f"{col} (kcal/mol)",
                scale=alt.Scale(domain=[lo - pad, hi + pad * 1.6], zero=False, nice=False),
                axis=alt.Axis(grid=False, tickCount=5, labelColor=MUTED, titleColor=MUTED,
                              titleFontWeight="normal", domainColor=LINE, tickColor=LINE)),
        tooltip=[alt.Tooltip("Site:N"), alt.Tooltip("Type:N"), alt.Tooltip(f"{col}:Q", format=".2f")],
    )
    dots = base.mark_circle(opacity=1, stroke="#fff", strokeWidth=2).encode(
        color=alt.condition(alt.datum.Lowest, alt.value(ACCENT), alt.value(NEUTRAL_MARK)),
        size=alt.condition(alt.datum.Lowest, alt.value(260), alt.value(150)),
    )
    labels = base.transform_filter(~alt.datum.Lowest).mark_text(
        align="left", dx=12, fontSize=12.5, color=MUTED).encode(text=alt.Text(f"{col}:Q", format=".2f"))
    labels += base.transform_filter(alt.datum.Lowest).mark_text(
        align="left", dx=14, fontSize=12.5, color=INK, fontWeight="bold").encode(text=alt.Text(f"{col}:Q", format=".2f"))
    layers = dots + labels if len(df) <= 12 else dots
    return (layers.properties(height=max(40 * len(df), 150))
            .configure_view(strokeWidth=0).configure(background="transparent"))


# ----------------------------------------------------------------------------
# UI pieces
# ----------------------------------------------------------------------------
def html(s):
    st.markdown(s, unsafe_allow_html=True)


def descriptor_card(name, chip, value, note):
    val = f'{value:.2f}<span>kcal/mol</span>' if value is not None else "—"
    return (f'<div class="card"><div class="card-top"><div class="card-name">{name}</div>'
            f'<div class="chip">{chip}</div></div><div class="card-value">{val}</div>'
            f'<div class="card-note">{note}</div></div>')


def mech_card(chip, title, eq, body):
    return (f'<div class="card mech"><span class="chip">{chip}</span><div class="mech-title">{title}</div>'
            f'<div class="mech-eq">{eq}</div><div class="mech-body">{body}</div></div>')


def sidebar():
    with st.sidebar:
        st.header("About")
        st.write(
            "Graph neural network models (Chemprop D-MPNN) trained on DFT data predict three "
            "thermodynamic descriptors of antioxidant reactivity directly from a SMILES string."
        )
        st.markdown(
            "- **IP** — ionization potential\n"
            "- **BDE** — O–H bond dissociation energy\n"
            "- **PA** — proton affinity\n\n"
            "All values are in **kcal/mol**. Lower values mean the corresponding step is more favourable."
        )
        st.divider()
        st.subheader("How to cite")
        st.markdown(
            "> Z. M. Wong; Y. S. Koo; Y. H. Lim; D. W. P. Tay; S. J. Ang. "
            "*High-Throughput Screening of Flavan-3-ol Antioxidants through DFT-Guided Machine Learning*. "
            f"Int. J. Quantum Chem. **2026**, 126 (15), e70270. [doi:10.1002/qua.70270]({DOI_URL})"
        )
        with st.expander("BibTeX"):
            st.code(BIBTEX, language="bibtex")
        st.divider()
        st.markdown(f"Source code and model checkpoints: [GitHub]({REPO_URL})")


def _use_example(smi):
    st.session_state.smiles_box = smi
    st.session_state.active = smi


def input_panel():
    with st.form("query", border=True):
        c1, c2 = st.columns([6, 1], vertical_alignment="bottom")
        c1.text_input("SMILES", key="smiles_box", placeholder="Paste a SMILES string, e.g. Oc1ccccc1")
        if c2.form_submit_button("Predict", type="primary", use_container_width=True):
            st.session_state.active = st.session_state.smiles_box.strip()
    cols = st.columns([1.1] + [2] * len(EXAMPLES), vertical_alignment="center")
    cols[0].caption("Examples")
    for col, (label, (name, smi)) in zip(cols[1:], EXAMPLES.items()):
        col.button(label, help=name, on_click=_use_example, args=(smi,), use_container_width=True)


def results(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        st.error("This SMILES string could not be parsed. Please check it and try again.")
        return
    try:
        with st.spinner("Running predictions…"):
            res = predict(smi)
    except Exception as e:  # noqa: BLE001
        st.error(f"Prediction failed: {e}")
        return

    sites = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "O" and a.GetTotalNumHs() > 0]
    num = {idx: n for n, idx in enumerate(sites, 1)}
    bde, pa = res["BDE_site"], res["PA_site"]
    has_oh = bool(sites)
    bde_min = min(bde, key=bde.get) if bde else None
    pa_min = min(pa, key=pa.get) if pa else None
    sites_df = pd.DataFrame({
        "Site": [f"Site {num[i]}" for i in sites],
        "Type": [site_kind(mol, i) for i in sites],
        "BDE": [bde[i] for i in sites],
        "PA": [pa[i] for i in sites],
    })

    if not mol.HasSubstructMatch(FLAVAN_CORE):
        st.warning(
            "This structure does not contain the flavan (2-phenylchromane) core shared by every molecule "
            "in the reference DFT set, so the values below are extrapolations and should be treated with care."
        )
    if not has_oh:
        st.info("No O–H groups were found, so only the ionization potential can be predicted.")

    # --- Headline descriptors ------------------------------------------------
    html('<div class="section-label">Predicted descriptors</div>')
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        html(descriptor_card("Ionization potential · IP", "SET-PT", res["IP"],
                             "Whole molecule. Lower = more easily oxidised."))
    with c2:
        note = (f"Molecule-level model. Site model: <b>site {num[bde_min]}</b> lowest at "
                f"<b>{bde[bde_min]:.2f}</b>." if has_oh else "No O–H bond available.")
        html(descriptor_card("Bond dissociation energy · BDE", "HAT",
                             res["BDE_mol"] if has_oh else None, note))
    with c3:
        note = (f"Molecule-level model. Site model: <b>site {num[pa_min]}</b> lowest at "
                f"<b>{pa[pa_min]:.2f}</b>." if has_oh else "No O–H group available.")
        html(descriptor_card("Proton affinity · PA", "SPLET", res["PA_mol"] if has_oh else None, note))

    # --- Structure + site-resolved results -----------------------------------
    html('<div class="section-label">Structure and site-resolved results</div>')
    left, right = st.columns([5, 6], gap="medium")
    with left, st.container(border=True, key="card_structure"):
        name = next((n for n, s in EXAMPLES.values() if s == smi), None)
        if name:
            html(f'<div class="mol-name">{name}</div>')
        html(
            '<div class="facts">'
            f'<div class="fact">Formula<b>{rdMolDescriptors.CalcMolFormula(mol)}</b></div>'
            f'<div class="fact">Mol. weight<b>{Descriptors.MolWt(mol):.2f} g/mol</b></div>'
            f'<div class="fact">O–H sites<b>{len(sites)}</b></div>'
            f'<div class="fact">Heavy atoms<b>{mol.GetNumHeavyAtoms()}</b></div></div>'
        )
        mode = "Site number"
        if has_oh:
            mode = st.segmented_control(
                "Label O–H sites by", ["Site number", "BDE", "PA"], default="Site number",
                key="label_mode",
            ) or "Site number"
        values = {"BDE": bde, "PA": pa}.get(mode)
        html(mol_svg(mol, sites, values))
        if values:
            st.caption(f"Predicted {mode} in kcal/mol at each O–H site. Darker badges mark lower (more favourable) values.")
        elif has_oh:
            st.caption("Numbered O–H groups are the sites used for site-specific BDE and PA predictions.")

    with right, st.container(border=True, key="card_sites"):
        if not has_oh:
            st.write("Site-resolved BDE and PA need at least one O–H group.")
        else:
            t_bde, t_pa, t_tab = st.tabs(["BDE by site", "PA by site", "Table"])
            for tab, col, lowest, text in (
                (t_bde, "BDE", bde_min, "has the weakest O–H bond, so it is the preferred site for hydrogen-atom donation."),
                (t_pa, "PA", pa_min, "is the most acidic O–H group, so it is the preferred site for deprotonation."),
            ):
                with tab:
                    d = sites_df.assign(Lowest=[i == lowest for i in sites])
                    html(f'<div class="callout"><b>Site {num[lowest]}</b> '
                         f'({d["Type"][sites.index(lowest)].lower()}, {d[col][sites.index(lowest)]:.2f} kcal/mol) {text}</div>')
                    st.altair_chart(site_chart(d, col), use_container_width=True, theme=None)
            with t_tab:
                st.dataframe(
                    sites_df, hide_index=True, use_container_width=True,
                    column_config={
                        "BDE": st.column_config.NumberColumn("BDE (kcal/mol)", format="%.2f"),
                        "PA": st.column_config.NumberColumn("PA (kcal/mol)", format="%.2f"),
                    },
                )

    # --- Mechanism summary ---------------------------------------------------
    html('<div class="section-label">Mechanism summary</div>')
    if has_oh:
        if bde_min == pa_min:
            headline = (f"<b>Site {num[bde_min]}</b> is predicted to be both the easiest hydroxyl to abstract a "
                        "hydrogen atom from (HAT) and the easiest to deprotonate (SPLET).")
        else:
            headline = (f"Hydrogen-atom transfer is predicted to favour <b>site {num[bde_min]}</b>, while "
                        f"deprotonation favours <b>site {num[pa_min]}</b>.")
        html(f'<div class="callout" style="margin-bottom:.8rem">{headline}</div>')
        near = int((sites_df["BDE"] <= bde[bde_min] + 2.0).sum()) - 1
        hat_body = (f"Governed by <b>BDE</b>. Weakest O–H bond at <b>site {num[bde_min]}</b> "
                    f"({bde[bde_min]:.2f} kcal/mol)"
                    + (f"; {near} other site{'s' if near > 1 else ''} lie within 2 kcal/mol." if near else "."))
        splet_body = (f"First step governed by <b>PA</b>. Most acidic O–H at <b>site {num[pa_min]}</b> "
                      f"({pa[pa_min]:.2f} kcal/mol).")
    else:
        hat_body = "Governed by <b>BDE</b>. Not applicable: the molecule has no O–H group."
        splet_body = "First step governed by <b>PA</b>. Not applicable: the molecule has no O–H group."
    m1, m2, m3 = st.columns(3, gap="medium")
    with m1:
        html(mech_card("HAT", "Hydrogen-atom transfer", "ArO–H → ArO• + H•", hat_body))
    with m2:
        html(mech_card("SET-PT", "Single-electron transfer, then proton transfer", "ArOH → ArOH•⁺ + e⁻",
                       f"First step governed by <b>IP</b>, a whole-molecule property: "
                       f"<b>{res['IP']:.2f} kcal/mol</b>."))
    with m3:
        html(mech_card("SPLET", "Sequential proton loss, then electron transfer", "ArOH → ArO⁻ + H⁺", splet_body))
    st.caption(
        "These descriptors are thermodynamic and describe the first step of each pathway; lower values are more "
        "favourable. Which pathway dominates in practice also depends on the solvent and on the radical being scavenged."
    )

    # --- Export --------------------------------------------------------------
    rows = [{"Property": "IP", "Type": "Molecular", "Site": "-", "Value (kcal/mol)": f"{res['IP']:.2f}"}]
    if has_oh:
        rows += [
            {"Property": "BDE", "Type": "Molecular", "Site": "-", "Value (kcal/mol)": f"{res['BDE_mol']:.2f}"},
            {"Property": "PA", "Type": "Molecular", "Site": "-", "Value (kcal/mol)": f"{res['PA_mol']:.2f}"},
        ]
        rows += [{"Property": "BDE", "Type": "Site-Specific", "Site": str(num[i]), "Value (kcal/mol)": f"{bde[i]:.2f}"} for i in sites]
        rows += [{"Property": "PA", "Type": "Site-Specific", "Site": str(num[i]), "Value (kcal/mol)": f"{pa[i]:.2f}"} for i in sites]
    df_final = pd.DataFrame(rows)
    df_final.insert(0, "SMILES", smi)
    html('<div class="section-label">Export</div>')
    with st.expander("All predicted values"):
        st.dataframe(df_final.drop(columns="SMILES"), hide_index=True, use_container_width=True)
    try:
        tag = Chem.MolToInchiKey(mol) or "molecule"
    except Exception:  # noqa: BLE001
        tag = "molecule"
    st.download_button(
        "Download results (CSV)", data=df_final.to_csv(index=False).encode("utf-8"),
        file_name=f"antioxidant_predictions_{tag}.csv", mime="text/csv",
    )


def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="🧪", layout="wide")
    html(CSS)
    st.session_state.setdefault("smiles_box", DEFAULT_SMILES)
    st.session_state.setdefault("active", DEFAULT_SMILES)

    sidebar()
    html(
        '<div class="hero-eyebrow">DFT-guided machine learning · Flavan-3-ol antioxidants</div>'
        f'<div class="hero-title">{APP_TITLE}</div>'
        '<div class="hero-sub">Enter a molecule as a SMILES string to predict its ionization potential, and the '
        'O–H bond dissociation energy and proton affinity of every hydroxyl group.</div>'
        f'<div class="hero-links"><a href="{DOI_URL}" target="_blank">Read the paper</a>'
        f'<a href="{REPO_URL}" target="_blank">Source code</a></div>'
    )
    html('<div class="section-label">Input</div>')
    input_panel()

    if st.session_state.active:
        results(st.session_state.active)
    else:
        st.error("Please enter a SMILES string.")


if __name__ == "__main__":
    main()
