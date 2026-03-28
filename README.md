# dft_gnn: Crystal GNN mini-tutorial

This tutorial recreates a bite-sized version of what a biomaterials / sustainable-materials ML scientist might do at a company like Erthos: use DFT-derived crystal structures to predict a property (formation energy per atom) for low-toxicity, low-energy inorganic candidates. We turn pymatgen structures into graphs, feed them into a lightweight PyTorch Geometric model, and use the predictions as a proxy for prioritizing greener materials or precursors for bio-based composites.

The focus is educational. Nothing here is production-ready or state-of-the-art, but the pipeline mirrors how one could blend DFT databases with ML to guide R&D for sustainable packaging, biomaterials, or refractory replacements.

## Pipeline overview
1. **Data loading** – `src/download_data.py` first queries Materials Project via the modern `mp-api` client (requires `MP_API_KEY`) and falls back to the older `matminer` helper. If both fail, the script exits so that no placeholder data is produced.
2. **Structure → graph** – `src/dataset.py` converts each structure into a graph (atoms = nodes, neighbor bonds = edges) using a simple distance cutoff.
3. **GNN model** – `src/model.py` defines a tiny GCN for regressing formation energy / other scalar properties.
4. **Training + evaluation** – `src/train_gnn.py` trains on the dataset, logs metrics, saves weights, and produces a predicted-vs-true scatter plot.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate            # or .\.venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## Running the tutorial
```bash
export MP_API_KEY=...         # ensure your key is set
python src/download_data.py
python src/train_gnn.py
```

The training script writes `models/gnn.pt` and `outputs/pred_vs_true.png`. Expect short runtimes on CPU. If you already have a CSV of structures, drop it in `data/materials_small.csv` with columns `material_id`, `formula`, `structure` (pymatgen JSON), and `target` to BYO dataset.

> **Note:** This repo is intentionally minimal for educational purposes. It is not optimized for accuracy, large-scale screening, or comparison with production-grade pipelines used in advanced materials discovery.
