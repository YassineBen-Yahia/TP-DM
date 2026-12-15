#!/usr/bin/env python3
"""Génère documentation/data_dictionary.csv et DATA_DICTIONARY.md."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.datasets import load  # noqa: E402
from src.dictionary import build_dictionary, dictionary_markdown  # noqa: E402

if __name__ == "__main__":
    dfs = {k: load(k) for k in ["tunisair", "nyc13", "nyc23"]}
    d = build_dictionary(dfs)
    out = ROOT / "documentation"
    out.mkdir(exist_ok=True)
    d.to_csv(out / "data_dictionary.csv", index=False)
    md = dictionary_markdown(d)
    mapping = pd.read_csv(ROOT / "data/consolidated/schema_mapping_proposal.csv")
    md += "\n## Correspondance simplifiée entre sources\n\n| Nom standard | Tunisair (Zindi) | nycflights13/23 | BTS | Remarque |\n|---|---|---|---|---|\n"
    for r in mapping.itertuples():
        md += f"| `{r.standard_name}` | {r.tunisair_zindi} | {r.nycflights13_23} | {r.bts_ontime} | {r.remark_fr if isinstance(r.remark_fr, str) else ''} |\n"
    (out / "DATA_DICTIONARY.md").write_text(md, encoding="utf-8")
    print(f"{len(d)} variables documentées ; non vérifiées : {(d.definition_verified != 'oui').sum()}")
