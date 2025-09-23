import os
import json
import pandas as pd
from datetime import datetime
from typing import Optional
from .config import CONFIG
from .data_loader import read_sales_file, standardize_columns, ensure_required_columns
from .attribute_extractor import extract_dimensions, extract_colors
from .categorizer import NatureClassifier


def _col_as_str(df: pd.DataFrame, name: str) -> pd.Series:
    # Return the column as string if present; otherwise an empty Series aligned to df.index
    if name in df.columns:
        return df[name].astype(str)
    return pd.Series([""] * len(df), index=df.index, dtype="string")

def run_pipeline(input_path: str, output_dir: str, sheet: Optional[str] = None) -> str:
    os.makedirs(output_dir, exist_ok=True)
    df = read_sales_file(input_path, sheet=sheet)
    df, mapping = standardize_columns(df)
    ensure_required_columns(df)

    # quick visibility during debugging
    print("Mapped columns →", mapping)

    #  Safe text blob even if 'description' or 'universe' are absent
    df["_text_blob"] = (
        _col_as_str(df, "title") + " " +
        _col_as_str(df, "description") + " " +
        _col_as_str(df, "universe")
    ).str.strip()


    # 1) Attribute extraction (dimensions, colors)
    dim_L, dim_P, dim_H, dim_D, dim_unit, dim_raw = [], [], [], [], [], []
    colors = []
    for txt in df["_text_blob"]:
        d = extract_dimensions(txt)
        c = extract_colors(txt)
        dim_L.append(d.get("L") if d else None)
        dim_P.append(d.get("P") if d else None)
        dim_H.append(d.get("H") if d else None)
        dim_D.append(d.get("D") if d else None)
        dim_unit.append(d.get("unit") if d else None)
        dim_raw.append(d.get("raw") if d else None)
        colors.append(",".join(c) if c else None)

    df["dim_L"] = dim_L
    df["dim_P"] = dim_P
    df["dim_H"] = dim_H
    df["dim_D"] = dim_D
    df["dim_unit"] = dim_unit
    df["dim_raw"] = dim_raw
    df["extracted_colors"] = colors

    # 2) Modeling: out-of-fold predictions (no leakage)
    clf = NatureClassifier(random_state=42)
    oof = clf.oof_predict_with_proba(df, n_splits=5)
    df["predicted_nature"] = oof.y_pred
    df["predicted_confidence"] = oof.y_prob
    df["is_misclassified"] = (df["predicted_nature"].astype(str) != df["nature"].astype(str))

    # 3) Recategorization with threshold
    df["recategorized_nature"] = df.apply(
        lambda r: r["predicted_nature"] if r["predicted_confidence"] >= CONFIG.CONFIDENCE_THRESHOLD else r["nature"],
        axis=1
    )
    df["recategorized_flag"] = (df["recategorized_nature"].astype(str) != df["nature"].astype(str))

    # 4) Summary
    summary = {
        "rows_total": int(len(df)),
        "potential_misclassified": int(df["is_misclassified"].sum()),
        "recategorized_count": int(df["recategorized_flag"].sum()),
        "confidence_threshold": CONFIG.CONFIDENCE_THRESHOLD,
        "timestamp": datetime.now().isoformat(timespec="seconds")
    }

    # Save outputs
    basename = os.path.splitext(os.path.basename(input_path))[0]
    out_csv = os.path.join(output_dir, f"{basename}_categorized_output.csv")
    out_json = os.path.join(output_dir, f"{basename}_summary.json")

    # Drop helper column
    df.drop(columns=["_text_blob"], inplace=True, errors="ignore")

    df.to_csv(out_csv, index=False)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return out_csv

