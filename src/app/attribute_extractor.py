import re
from typing import Dict, List, Optional
from .config import CONFIG
from .text_utils import normalize_text

# --- Precompiled helpers ---
# Normalize separators that often break color phrases (e.g., "bleu-marine", "noir/blanc")
SEP_NORMALIZE_RE = re.compile(r"[-/]+")
# Avoid matching numbers embedded inside SKUs/words (require non-alnum boundary)
NUM_LEFT_BOUND = r"(?:(?<=\b)|(?<=\s)|(?<=^))"
NUM_RIGHT_BOUND = r"(?=(?:\b|\s|$))"

# DIMENSIONS
# Examples handled:
#  - "140x190", "140 x 190", "L 140 x P 190 x H 50 cm"
#  - "Ø 50 cm", "diametre 50 mm"
# Hardening rules:
#  - Single-value matches are accepted ONLY if a label (L/P/H/D/diametre/Ø) OR a unit (mm/cm/m) is present
#  - Unit must end at a word boundary (avoid "m" bleeding into next word like "memo")
#  - Do not match numbers embedded in alphanumerics (SKU codes)
DIM_NUM = r"(?P<val>\d{2,4})"
DIM_NUM2 = r"(?P<val2>\d{2,4})"
DIM_NUM3 = r"(?P<val3>\d{1,4})"
DIM_LABEL = r"(?P<label>[lLhHpPØoO]|diametre|diameter|d)\s*"
DIM_SEP = r"(?:x|\*|×)"
DIM_UNIT = r"(?P<unit>mm|cm|m)\b(?![A-Za-z])"

# With label first (e.g., "L 140 x P 190 x H 50 cm")
DIM_WITH_LABEL = (
    rf"{NUM_LEFT_BOUND}(?:{DIM_LABEL})?{DIM_NUM}"
    rf"(?:\s*{DIM_SEP}\s*{DIM_NUM2})?"
    rf"(?:\s*{DIM_SEP}\s*{DIM_NUM3})?"
    rf"(?:\s*{DIM_UNIT})?{NUM_RIGHT_BOUND}"
)
DIM_RE = re.compile(DIM_WITH_LABEL)

LABEL_TRANSLATE = {
    "l": "L", "L": "L", "h": "H", "H": "H", "p": "P", "P": "P",
    "d": "D", "diametre": "D", "diameter": "D", "o": "D", "O": "D", "Ø": "D"
}

# COLORS
# Sort longer phrases first to match "bleu marine" before "bleu"
COLOR_WORDS = sorted(set(CONFIG.COLORS), key=lambda x: -len(x))
COLOR_RE = re.compile(r"\b(" + "|".join(map(re.escape, COLOR_WORDS)) + r")\b", re.IGNORECASE)

def _normalize_separators(text: str) -> str:
    # Turn hyphens/slashes into spaces to help multi-word color matches
    return SEP_NORMALIZE_RE.sub(" ", text)

def extract_dimensions(text: Optional[str]) -> Optional[Dict]:
    if not text:
        return None
    t = normalize_text(text)
    out: Dict = {"unit": None, "L": None, "P": None, "H": None, "D": None, "raw": None}

    for m in DIM_RE.finditer(t):
        label = m.group("label")
        v1 = m.group("val")
        v2 = m.group("val2")
        v3 = m.group("val3")
        unit = m.group("unit")

        # Parse ints
        vals = [int(v) for v in (v1, v2, v3) if v]

        if not vals:
            continue

        # Enforce rule for single-value detections: require label or unit
        if len(vals) == 1 and not (label or unit):
            continue

        if unit:
            out["unit"] = unit

        if label:
            lbl = LABEL_TRANSLATE.get(label)
            if lbl == "D":
                out["D"] = vals[0]
            elif lbl == "L":
                out["L"] = vals[0]
                if len(vals) > 1:
                    out["P"] = vals[1]
                if len(vals) > 2:
                    out["H"] = vals[2]
            elif lbl == "P":
                out["P"] = vals[0]
            elif lbl == "H":
                out["H"] = vals[0]
        else:
            # No label: interpret standard L x P x H only if >=2 values
            if len(vals) == 2:
                out["L"], out["P"] = vals
            elif len(vals) >= 3:
                out["L"], out["P"], out["H"] = vals[:3]
            # Single value without label is already filtered above

        out["raw"] = m.group(0)

    if all(out[k] is None for k in ("L", "P", "H", "D")):
        return None
    return out

def extract_colors(text: Optional[str]) -> List[str]:
    if not text:
        return []
    t = normalize_text(text)
    t = _normalize_separators(t)  # help "bleu-marine" / "noir/blanc"
    found = {m.group(1).lower() for m in COLOR_RE.finditer(t)}
    normalized = []
    for c in found:
        c = c.replace("argente", "argenté")
        normalized.append(c)
    return sorted(set(normalized))
