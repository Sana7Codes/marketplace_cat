from typing import Dict, Tuple
import os
import pandas as pd
from .config import CONFIG

def _choose_engine(path: str) -> Dict:
    # Choisit automatiquement le "moteur" Excel selon l'extension
    ext = os.path.splitext(path)[1].lower()
    if ext == ".xlsb":
        return {"engine": "pyxlsb"}
    return {}

def read_sales_file(path: str, sheet: str | None = None) -> pd.DataFrame:
    kwargs = _choose_engine(path)
    if sheet:
        df = pd.read_excel(path, sheet_name=sheet, **kwargs)
    else:
        df = pd.read_excel(path, **kwargs)
    return df

def standardize_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
    # Mappe colonnes sources -> noms canoniques (universe, nature, seller, title, description)
    mapping: Dict[str, str] = {}
    lower_cols = {c.lower(): c for c in df.columns}
    for canon, aliases in CONFIG.COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in lower_cols:
                mapping[lower_cols[alias]] = canon
                break
    # Renomme ce qu'on a trouvé, garde le reste tel quel
    df = df.rename(columns=mapping)
    return df, mapping

def ensure_required_columns(df: pd.DataFrame) -> None:
    # On exige au moins la colonne 'nature' + un champ texte (title/description)
    if "nature" not in df.columns:
        raise ValueError("Colonne 'nature' introuvable. Vérifie les en-têtes ou adapte COLUMN_ALIASES.")
    if not any(c in df.columns for c in ("title", "description")):
        raise ValueError("Aucun champ texte ('title' ou 'description') détecté.")

