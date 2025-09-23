from dataclasses import dataclass
from typing import Dict, List

@dataclass(frozen=True)
class AppConfig:
    COLUMN_ALIASES: Dict[str, List[str]] = None
    CONFIDENCE_THRESHOLD: float = 0.70
    COLORS: List[str] = None
    DIMENSION_UNITS: List[str] = None

    def __post_init__(self):
        object.__setattr__(self, "COLUMN_ALIASES", {
    "universe":  ["univers", "universe", "cat1", "univers_l1"],
    "nature":    ["nature", "category", "cat2", "nature_l2"],
    "seller":    ["vendeur", "seller", "vendor", "marchand"],
    "title": [
        "libelle", "libellé", "titre", "title", "product_name", "nom_produit",
        "libellé produit", "libelle produit", "libellé_produit", "libelle_produit"
    ],
    "description": ["description", "desc", "product_description", "descriptif"]
})
        object.__setattr__(self, "COLORS", [
            "blanc","noir","gris","beige","bleu","rouge","vert","jaune","marron","rose",
            "violet","orange","doré","argente","argenté","transparent","naturel","taupe",
            "chêne","noyer","anthracite","écru","ivoire","kaki","bleu marine","bleu ciel"
        ])
        object.__setattr__(self, "DIMENSION_UNITS", ["mm", "cm", "m"])

CONFIG = AppConfig()
