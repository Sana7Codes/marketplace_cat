import re
from typing import Iterable, Optional
from unidecode import unidecode

SPACE_RE = re.compile(r"\s+")

def normalize_text(text: Optional[str]) -> str:
    if text is None:
        return ""
    txt = unidecode(str(text))           
    txt = txt.lower()                     
    txt = SPACE_RE.sub(" ", txt).strip()  
    return txt

def join_text(parts: Iterable[str]) -> str:
    # Concatène des bouts de texte en les normalisant pour créer une "vue" texte unique
    clean = [normalize_text(p) for p in parts if p is not None and str(p).strip() != ""]
    return " | ".join(clean)
