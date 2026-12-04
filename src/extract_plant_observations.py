"""
Extract and Compress Paired Before/After Safety Observation Photos + Structured Data
from the 876 MB Excel file ('All Observation Master sheet Plant 1.xlsx').
Shrinks 615 embedded PNGs (876 MB) into crisp web-ready JPG thumbnails (~15-20 MB total)
and links each photo to its exact observation row via Excel's richData XML chain.
"""

from __future__ import annotations

import datetime as dt
import io
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
from PIL import Image

from external_datasets import map_critical_risk_to_hazard

SRC_XLSX = Path(r"C:\Users\roham\Downloads\All Observation Master sheet Plant 1.xlsx")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "data" / "plant1_observations"
PHOTOS_DIR = OUT_DIR / "photos"
OUT_CSV = OUT_DIR / "observations_with_photos.csv"

NS_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
NS_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
NS_XLRD = "http://schemas.microsoft.com/office/spreadsheetml/2017/richdata"
NS_PKG_REL = "http://schemas.openxmlformats.org/package/2006/relationships"


def _excel_serial_to_date(val: str) -> str:
    s = str(val or "").strip()
    if not s:
        return ""
    # Excel serial number (e.g., 46188)
    try:
        num = float(s)
        if 35000 <= num <= 60000:
            base = dt.date(1899, 12, 30)
            return (base + dt.timedelta(days=int(num))).isoformat()
    except ValueError:
        pass
    # dd.mm.yyyy or dd/mm/yyyy
    m = re.match(r"^(\d{1,2})[./-](\d{1,2})[./-](\d{2,4})$", s)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if y < 100:
            y += 2000
        try:
            return dt.date(y, mo, d).isoformat()
        except ValueError:
            pass
    return s


def _build_vm_to_media_map(z: zipfile.ZipFile) -> dict[int, str]:
    """Map 1-based Excel cell `vm` attribute -> zip path `xl/media/imageX.png`."""
    # 1. richValueRel.xml.rels: rId -> xl/media/imageX.png
    rels_root = ET.fromstring(z.read("xl/richData/_rels/richValueRel.xml.rels"))
    rid_to_media: dict[str, str] = {}
    for rel in rels_root.findall(f"{{{NS_PKG_REL}}}Relationship"):
        target = rel.attrib["Target"].replace("../", "xl/")
        rid_to_media[rel.attrib["Id"]] = target

    # 2. richValueRel.xml: index -> rId
    rv_rel_root = ET.fromstring(z.read("xl/richData/richValueRel.xml"))
    rel_idx_to_media: list[str] = []
    for rel in rv_rel_root:
        rid = rel.attrib.get(f"{{{NS_REL}}}id", "")
        rel_idx_to_media.append(rid_to_media.get(rid, ""))

    # 3. rdrichvalue.xml: rv_idx -> rel_idx (first <v>)
    rv_root = ET.fromstring(z.read("xl/richData/rdrichvalue.xml"))
    rv_to_media: list[str] = []
    for rv in rv_root.findall(f"{{{NS_XLRD}}}rv"):
        vs = rv.findall(f"{{{NS_XLRD}}}v")
        if vs and vs[0].text is not None and vs[0].text.isdigit():
            idx = int(vs[0].text)
            rv_to_media.append(rel_idx_to_media[idx] if idx < len(rel_idx_to_media) else "")
        else:
            rv_to_media.append("")

    # 4. metadata.xml: valueMetadata bk (1-based vm) -> futureMetadata bk -> rvb i -> rv_idx
    meta_root = ET.fromstring(z.read("xl/metadata.xml"))
    future_bks: list[int] = []
    for fm in meta_root.findall(f"{{{NS_MAIN}}}futureMetadata"):
        for bk in fm.findall(f"{{{NS_MAIN}}}bk"):
            rvb = bk.find(f".//{{{NS_XLRD}}}rvb")
            future_bks.append(int(rvb.attrib["i"]) if rvb is not None else -1)

    vm_to_media: dict[int, str] = {}
    val_meta = meta_root.find(f"{{{NS_MAIN}}}valueMetadata")
    if val_meta is not None:
        for vm_1based, bk in enumerate(val_meta.findall(f"{{{NS_MAIN}}}bk"), start=1):
            rc = bk.find(f"{{{NS_MAIN}}}rc")
            if rc is not None:
                f_idx = int(rc.attrib["v"])
                if 0 <= f_idx < len(future_bks):
                    rv_idx = future_bks[f_idx]
                    if 0 <= rv_idx < len(rv_to_media) and rv_to_media[rv_idx]:
                        vm_to_media[vm_1based] = rv_to_media[rv_idx]
    else:
        # Direct 1-to-1 fallback if valueMetadata omitted
        for i, rv_idx in enumerate(future_bks, start=1):
            if 0 <= rv_idx < len(rv_to_media) and rv_to_media[rv_idx]:
                vm_to_media[i] = rv_to_media[rv_idx]

    return vm_to_media


def extract_observations_and_photos(max_dim: int = 640, jpeg_quality: int = 78) -> dict:
    if not SRC_XLSX.exists():
        raise FileNotFoundError(f"Source file not found: {SRC_XLSX}")

    PHOTOS_DIR.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(SRC_XLSX) as z:
        vm_to_media = _build_vm_to_media_map(z)

        # Shared strings
        ss_root = ET.fromstring(z.read("xl/sharedStrings.xml"))
        ss = ["".join(si.itertext()) for si in ss_root.findall(f"{{{NS_MAIN}}}si")]

        # Parse sheet1
        s_root = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        rows_xml = s_root.findall(f".//{{{NS_MAIN}}}sheetData/{{{NS_MAIN}}}row")

        records = []
        media_saved_cache: dict[str, str] = {}
        owner_map: dict[str, str] = {}

        def save_compressed_media(zip_media_path: str, prefix: str) -> str:
            if not zip_media_path or zip_media_path not in z.namelist():
                return ""
            if zip_media_path in media_saved_cache:
                return media_saved_cache[zip_media_path]
            raw = z.read(zip_media_path)
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            stem = Path(zip_media_path).stem
            out_name = f"{prefix}_{stem}.jpg"
            img.save(PHOTOS_DIR / out_name, format="JPEG", quality=jpeg_quality, optimize=True)
            media_saved_cache[zip_media_path] = out_name
            return out_name

        for r in rows_xml:
            r_num = int(r.attrib.get("r", "0"))
            if r_num < 4:
                continue

            cols: dict[str, str] = {}
            vms: dict[str, int] = {}
            for c in r.findall(f"{{{NS_MAIN}}}c"):
                ref = c.attrib.get("r", "")
                col_let = re.sub(r"\d+", "", ref)
                if "vm" in c.attrib:
                    vms[col_let] = int(c.attrib["vm"])
                t = c.attrib.get("t")
                v = c.find(f"{{{NS_MAIN}}}v")
                val = v.text if v is not None else ""
                if t == "s" and val.isdigit():
                    val = ss[int(val)]
                cols[col_let] = str(val or "").strip()

            obs_text = cols.get("G", "")
            if not obs_text and "H" not in vms:
                continue

            raw_owner = cols.get("J", "").strip()
            if raw_owner:
                if raw_owner not in owner_map:
                    owner_map[raw_owner] = f"Owner_{len(owner_map) + 1:02d}"
                anon_owner = owner_map[raw_owner]
            else:
                anon_owner = "Unassigned"

            before_zip = vm_to_media.get(vms.get("H", -1), "")
            after_zip = vm_to_media.get(vms.get("N", -1), "")
            before_file = save_compressed_media(before_zip, "before")
            after_file = save_compressed_media(after_zip, "after")

            priority = cols.get("F", "").strip().title() or "Medium"
            if priority not in ("High", "Medium", "Low"):
                priority = "Medium"

            closing_date = _excel_serial_to_date(cols.get("M", ""))
            action_taken = cols.get("L", "")
            status = "Closed" if (closing_date or after_file or action_taken) else "Open"
            hazard = map_critical_risk_to_hazard(obs_text, cols.get("I", ""))

            records.append({
                "Obs_No": cols.get("A", str(len(records) + 1)),
                "Date": _excel_serial_to_date(cols.get("B", "")),
                "Location": cols.get("C", "") or "Plant 1",
                "Area": cols.get("D", "") or "General",
                "Dept": cols.get("E", "") or "Insulation",
                "Priority_Level": priority,
                "Hazard_Type": hazard,
                "Observation": obs_text,
                "Action_Recommendation": cols.get("I", ""),
                "Responsibility": anon_owner,
                "Target_Date": _excel_serial_to_date(cols.get("K", "")),
                "Action_Taken": action_taken,
                "Closing_Date": closing_date,
                "Status": status,
                "Before_Photo": before_file,
                "After_Photo": after_file,
            })

    df = pd.DataFrame(records)
    df.to_csv(OUT_CSV, index=False)

    total_jpg_mb = sum(f.stat().st_size for f in PHOTOS_DIR.glob("*.jpg")) / (1024 * 1024)
    return {
        "rows_extracted": len(df),
        "before_photos": int((df["Before_Photo"] != "").sum()),
        "after_photos": int((df["After_Photo"] != "").sum()),
        "paired_before_after": int(((df["Before_Photo"] != "") & (df["After_Photo"] != "")).sum()),
        "unique_jpgs_saved": len(media_saved_cache),
        "total_compressed_mb": round(total_jpg_mb, 2),
        "original_excel_mb": round(SRC_XLSX.stat().st_size / (1024 * 1024), 2),
    }


if __name__ == "__main__":
    summary = extract_observations_and_photos()
    print("Extraction complete:", summary)
