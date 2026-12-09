# 🧪 Thermodynamic Descriptor Predictor for Antioxidant Reactivity

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://antioxidant-predict.streamlit.app)
[![DOI](https://img.shields.io/badge/DOI-10.1002%2Fqua.70270-0F766E)](https://doi.org/10.1002/qua.70270)
[![License: MIT](https://img.shields.io/badge/License-MIT-0F766E.svg)](LICENSE)

This repository contains the source code, trained models and reference data for a web application that predicts three thermodynamic descriptors of antioxidant reactivity directly from a molecule's SMILES string:

| Descriptor | Meaning | Level | Related mechanism |
|---|---|---|---|
| **IP** | Ionization potential | Whole molecule | SET-PT (single-electron transfer, then proton transfer) |
| **BDE** | O–H bond dissociation energy | Whole molecule and every O–H site | HAT (hydrogen-atom transfer) |
| **PA** | Proton affinity | Whole molecule and every O–H site | SPLET (sequential proton loss, then electron transfer) |

All values are reported in **kcal/mol**; lower values mean the corresponding step is more favourable.

The application is built with Streamlit and uses Graph Neural Network (GNN) models developed with Chemprop and PyTorch Lightning, trained on DFT data for flavan-3-ol derivatives.

![App Screenshot](assets/screenshot.png)

## 🚀 Live Application

You can access the live application here: **[Thermodynamic Descriptor Predictor for Antioxidant Reactivity](https://antioxidant-predict.streamlit.app)**

## ✨ Features

- **Predict from SMILES** — paste any SMILES string, or load one of the built-in examples (catechin, epicatechin, EGC, ECG, EGCG) with one click.
- **Headline descriptors** — molecule-level IP, BDE and PA shown side by side, each tagged with the antioxidant mechanism it relates to.
- **Annotated structure** — every O–H site is numbered on the 2D structure, and the labels can be switched to show the predicted BDE or PA at each site.
- **Site-resolved results** — a chart and table of BDE and PA for each hydroxyl group, with the most favourable site highlighted and each site marked as phenolic or aliphatic.
- **Mechanism summary** — which site is favoured for hydrogen-atom donation (HAT) and for deprotonation (SPLET), alongside the IP for the SET-PT pathway.
- **Molecule information** — formula, molecular weight, number of O–H sites and heavy atoms.
- **Applicability check** — a notice is shown when the input does not contain the flavan (2-phenylchromane) core shared by the molecules in the reference DFT set, since predictions for such structures are extrapolations.
- **CSV export** — download all predicted values for the current molecule.

## 📂 Repository Structure

```
├── app.py                   # Streamlit application
├── requirements.txt         # Python dependencies
├── packages.txt             # System packages for Streamlit Community Cloud
├── .streamlit/config.toml   # App theme
├── checkpoints/             # Trained model checkpoints
└── assets/
    ├── DFT-data.json        # DFT reference data
    └── screenshot.png
```

**Model checkpoints.** Five models are provided: IP, molecule-level BDE, molecule-level PA, site-specific BDE and site-specific PA. Each comes in two versions: the original checkpoint trained with MPS (Metal Performance Shaders) and a CPU-compatible conversion (suffix `_cpu`). The app uses the `_cpu` versions so that it runs on any platform.

**DFT data.** `assets/DFT-data.json` holds the DFT-computed IP, BDE and PA values for 1,235 molecules. Each entry lists the parent molecule and, for every descriptor, the initial and optimized SMILES of the species together with its value.

## 💻 Running Locally

Python 3.11 is recommended (the pinned RDKit version does not support newer Python releases).

```bash
git clone https://github.com/omarvino/antioxidant.git
cd antioxidant
pip install -r requirements.txt
streamlit run app.py
```

The app runs on CPU only; no GPU is required.


## 📖 Citation

This web application and the underlying models were developed as part of our research. If you use this tool in your work, please cite our manuscript:

> **Z. M. Wong; Y. S. Koo; Y. H. Lim; D. W. P. Tay; S. J. Ang. (2026). *High-Throughput Screening of Flavan-3-ol Antioxidants through DFT-Guided Machine Learning*.**  
> **International Journal of Quantum Chemistry**, *126(15)*, e70270.  
> **DOI:** [https://doi.org/10.1002/qua.70270](https://doi.org/10.1002/qua.70270)

```bibtex
@article{wong2026flavan3ol,
  author  = {Wong, Z. M. and Koo, Y. S. and Lim, Y. H. and Tay, D. W. P. and Ang, S. J.},
  title   = {High-Throughput Screening of Flavan-3-ol Antioxidants through DFT-Guided Machine Learning},
  journal = {International Journal of Quantum Chemistry},
  year    = {2026},
  volume  = {126},
  number  = {15},
  pages   = {e70270},
  doi     = {10.1002/qua.70270}
}
```

## 📝 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
