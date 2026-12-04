"""
External Benchmark & Multimodal EHS Datasets Integration
1. Kaggle: IHM Stefanini Industrial Safety and Health Analytics Database (425 records, 12 plants, 3 countries)
2. Hugging Face: itssid/EHS_CUSTOM (13 multimodal workplace safety image + text samples)
"""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXT_DIR = PROJECT_ROOT / "data" / "external"
STEFANINI_CSV = EXT_DIR / "ihm_stefanini_industrial_safety.csv"
EHS_CUSTOM_DIR = EXT_DIR / "ehs_custom"
EHS_CUSTOM_META = EHS_CUSTOM_DIR / "metadata.json"
PLANT1_OBS_DIR = PROJECT_ROOT / "data" / "plant1_observations"
PLANT1_OBS_CSV = PLANT1_OBS_DIR / "observations_with_photos.csv"
PLANT1_PHOTOS_DIR = PLANT1_OBS_DIR / "photos"

LEVEL_TO_CATEGORY = {
    "I": "No Severity",
    "II": "Low Severity",
    "III": "Medium Severity",
    "IV": "High Severity",
    "V": "High Severity",
    "VI": "High Severity",
}


def map_critical_risk_to_hazard(critical_risk: str, description: str = "") -> str:
    cr = str(critical_risk or "").lower()
    desc = str(description or "").lower()
    text = f"{cr} {desc}"

    if any(k in text for k in ["cut", "blade", "knife", "sharp", "scissor", "lacerat"]):
        return "Sharp Edge / Cut"
    if any(k in text for k in ["electr", "arc", "short circuit", "shock", "voltage", "cable"]):
        return "Electrical"
    if any(k in text for k in ["chemical", "acid", "fume", "gas", "toxic", "vapor", "solvent"]):
        return "Chemical / Fumes"
    if any(k in text for k in ["burn", "hot", "thermal", "fire", "steam", "molten", "slag", "heat"]):
        return "Thermal / Hot Surface"
    if any(k in text for k in ["vehicle", "truck", "forklift", "traffic", "revers", "crane", "loader", "transport", "mobile equipment"]):
        return "Material Handling / Vehicle"
    if any(k in text for k in ["press", "pinch", "guard", "rotating", "conveyor", "crushed", "caught between", "machine", "drill", "entangle"]):
        return "Machine Guarding"
    if any(k in text for k in ["fall", "slip", "trip", "stairs", "floor", "walkway", "height", "scaffold"]):
        return "Housekeeping / Slip"
    if any(k in text for k in ["manual tool", "wrench", "hammer", "spanner", "ergonom", "strain", "lift", "posture"]):
        return "Ergonomic / Tool Slip"
    return "Machine Guarding"


def load_stefanini_dataset() -> pd.DataFrame:
    if not STEFANINI_CSV.exists():
        return pd.DataFrame()
    df = pd.read_csv(STEFANINI_CSV)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    df["Date_dt"] = pd.to_datetime(df["Data"], errors="coerce")
    df["Date"] = df["Date_dt"].dt.strftime("%Y-%m-%d")
    df["Category"] = df["Accident Level"].map(LEVEL_TO_CATEGORY).fillna("Low Severity")
    df["Hazard_Type"] = [
        map_critical_risk_to_hazard(cr, desc)
        for cr, desc in zip(df["Critical Risk"], df["Description"])
    ]
    df["Worker_Type"] = df["Employee or Third Party"].apply(
        lambda x: "Permanent" if str(x).strip().lower() == "employee" else "Contract"
    )
    return df


def load_ehs_custom_samples() -> list[dict]:
    if not EHS_CUSTOM_META.exists():
        return []
    items = json.loads(EHS_CUSTOM_META.read_text(encoding="utf-8"))
    for it in items:
        it["image_path"] = str(EHS_CUSTOM_DIR / it["image_file"])
    return items


def load_plant1_observations() -> pd.DataFrame:
    if not PLANT1_OBS_CSV.exists():
        return pd.DataFrame()
    df = pd.read_csv(PLANT1_OBS_CSV).fillna("")
    df["Before_Path"] = df["Before_Photo"].apply(
        lambda f: str(PLANT1_PHOTOS_DIR / f) if f else ""
    )
    df["After_Path"] = df["After_Photo"].apply(
        lambda f: str(PLANT1_PHOTOS_DIR / f) if f else ""
    )
    return df
