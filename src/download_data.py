"""Utility script to fetch a small sustainable-materials dataset.

Requires a Materials Project API key via ``MP_API_KEY``. The script attempts the
modern ``mp-api`` client first and falls back to the older matminer helper. If
both fail, it exits without writing data so that downstream scripts do not train
on synthetic placeholders.
"""

from __future__ import annotations
import logging
import os
from pathlib import Path
from typing import List

import pandas as pd

from config import get_config


logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

SUSTAINABLE_ELEMENTS: List[str] = [
    "C",
    "H",
    "O",
    "N",
    "Si",
    "P",
    "S",
    "Mg",
    "Ca",
]


def fetch_from_mp_api(api_key: str, max_entries: int = 250) -> pd.DataFrame:
    """Query Materials Project using the modern mp-api client."""

    try:
        from mp_api.client import MPRester
    except ImportError as exc:  # pragma: no cover - runtime dependency
        raise RuntimeError("mp-api is not installed") from exc

    fields = [
        "material_id",
        "formula_pretty",
        "structure",
        "formation_energy_per_atom",
    ]

    rows: dict[str, dict] = {}
    with MPRester(api_key) as mpr:
        for element in SUSTAINABLE_ELEMENTS:
            docs = mpr.materials.summary.search(
                elements=[element],
                num_elements=(1, 4),
                energy_above_hull=(None, 0.1),
                fields=fields,
                chunk_size=200,
            )
            for doc in docs:
                if doc.material_id in rows:
                    continue
                rows[doc.material_id] = {
                    "material_id": doc.material_id,
                    "formula": doc.formula_pretty,
                    "structure": doc.structure.to_json(),
                    "target": doc.formation_energy_per_atom,
                }
                if len(rows) >= max_entries:
                    break
            if len(rows) >= max_entries:
                break

    if not rows:
        raise RuntimeError("mp-api query returned no entries. Check filters/API key.")

    logging.info("Retrieved %d entries from mp-api", len(rows))
    return pd.DataFrame(list(rows.values()))


def fetch_from_materials_project(api_key: str) -> pd.DataFrame:
    """Query a lightweight dataset from Materials Project.

    Returns a DataFrame with serialized structures ready for saving to CSV.
    """

    try:
        from matminer.data_retrieval.retrieve_MP import MPDataRetrieval
    except ImportError as exc:  # pragma: no cover - runtime dependency
        raise RuntimeError("matminer is not installed") from exc

    mpdr = MPDataRetrieval(api_key=api_key)
    logging.info("Querying Materials Project for sustainable-ish chemistries...")
    criteria = {
        "elements": {"$in": SUSTAINABLE_ELEMENTS},
        "nelements": {"$lte": 4},
        "e_above_hull": {"$lt": 0.1},
    }
    properties = [
        "material_id",
        "pretty_formula",
        "structure",
        "formation_energy_per_atom",
    ]
    df = mpdr.get_dataframe(criteria=criteria, properties=properties, index_mpid=False)

    if df.empty:
        raise RuntimeError("Materials Project query returned no results")

    df = df.head(250)
    logging.info("Retrieved %d entries from Materials Project", len(df))

    df = df.rename(columns={"pretty_formula": "formula"})
    df["structure"] = df["structure"].apply(lambda s: s.to_json())
    df = df[["material_id", "formula", "structure", "formation_energy_per_atom"]]
    df = df.rename(columns={"formation_energy_per_atom": "target"})
    return df


def main() -> None:
    cfg = get_config()
    data_path = Path(cfg.data_path)
    data_path.parent.mkdir(parents=True, exist_ok=True)

    api_key = os.environ.get("MP_API_KEY")
    if not api_key:
        raise RuntimeError("MP_API_KEY is not set. Cannot download data.")

    try:
        df = fetch_from_mp_api(api_key)
    except Exception as exc:  # pragma: no cover - best-effort
        logging.warning("Failed to download via mp-api: %s", exc)
        df = fetch_from_materials_project(api_key)

    df.to_csv(data_path, index=False)
    logging.info("Saved dataset to %s", data_path)


if __name__ == "__main__":
    main()
