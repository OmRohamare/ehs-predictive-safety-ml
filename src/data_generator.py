"""
Domain-Grounded Synthetic EHS Data Generator
Calibrated to Plant 1 Manufacturing EHS Schema & Distributions.
Supports both initial bulk generation (2,000+ incidents, 3,000+ observations, 350+ trainings)
and continuous live streaming of new realistic records.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

INCIDENTS_CSV = DATA_DIR / "incidents.csv"
TRAININGS_CSV = DATA_DIR / "trainings.csv"
OBSERVATIONS_CSV = DATA_DIR / "observations.csv"

DEPARTMENTS = {
    "Baffle": {
        "locations": ["Sticky Line 2", "Press 30 Ton", "Palletizer Area", "Stamper Zone", "Baffle Line 1"],
        "weight": 0.22,
        "base_risk": 1.35,
        "hazards": {"Sharp Edge / Cut": 0.48, "Electrical": 0.16, "Ergonomic / Tool Slip": 0.18, "Machine Guarding": 0.10, "Housekeeping / Slip": 0.08},
        "owner": "Owner_Baffle",
    },
    "Insulation": {
        "locations": ["Roller Cutting Area", "400T-5 IR Oven", "Pasting MC 2", "Curing Line", "Insulation Bay"],
        "weight": 0.18,
        "base_risk": 1.25,
        "hazards": {"Sharp Edge / Cut": 0.42, "Machine Guarding": 0.22, "Electrical": 0.18, "Thermal / Hot Surface": 0.12, "Housekeeping / Slip": 0.06},
        "owner": "Owner_Insulation",
    },
    "Dispatch": {
        "locations": ["Dock Area", "Shipping Bay", "Dispatch Area", "Loading Ramp"],
        "weight": 0.13,
        "base_risk": 1.15,
        "hazards": {"Material Handling / Vehicle": 0.52, "Sharp Edge / Cut": 0.24, "Ergonomic / Tool Slip": 0.14, "Housekeeping / Slip": 0.10},
        "owner": "Owner_Dispatch",
    },
    "Store": {
        "locations": ["Rack Area", "Raw Material Bay", "Store Unloading", "Stacker Aisle"],
        "weight": 0.12,
        "base_risk": 1.10,
        "hazards": {"Material Handling / Vehicle": 0.44, "Sharp Edge / Cut": 0.32, "Housekeeping / Slip": 0.14, "Ergonomic / Tool Slip": 0.10},
        "owner": "Owner_Store",
    },
    "Fiber": {
        "locations": ["EVA - 250 Kg Mixer", "Trim Opener V-Line", "Carding Unit", "Heavy Layer Line"],
        "weight": 0.11,
        "base_risk": 1.40,
        "hazards": {"Machine Guarding": 0.40, "Electrical": 0.28, "Sharp Edge / Cut": 0.14, "Thermal / Hot Surface": 0.10, "Housekeeping / Slip": 0.08},
        "owner": "Owner_Fiber",
    },
    "Quality": {
        "locations": ["QC Baffle Area", "Inspection Lab", "Incoming QC", "Testing Bench"],
        "weight": 0.07,
        "base_risk": 0.85,
        "hazards": {"Sharp Edge / Cut": 0.50, "Ergonomic / Tool Slip": 0.25, "Chemical / Fumes": 0.15, "Housekeeping / Slip": 0.10},
        "owner": "Owner_Quality",
    },
    "PD": {
        "locations": ["Oil Heating Unit", "PD Area", "Extrusion Zone", "Process Control"],
        "weight": 0.06,
        "base_risk": 1.20,
        "hazards": {"Thermal / Hot Surface": 0.36, "Electrical": 0.28, "Chemical / Fumes": 0.20, "Machine Guarding": 0.16},
        "owner": "Owner_PD",
    },
    "R&D": {
        "locations": ["Scale-Up Vessel", "Chemical Lab", "R&D Pilot Bay"],
        "weight": 0.05,
        "base_risk": 1.05,
        "hazards": {"Chemical / Fumes": 0.55, "Thermal / Hot Surface": 0.20, "Electrical": 0.15, "Sharp Edge / Cut": 0.10},
        "owner": "Owner_RD",
    },
    "HR & Admin": {
        "locations": ["Canteen Area", "Admin Block", "Main Gate", "Utility Room"],
        "weight": 0.06,
        "base_risk": 0.70,
        "hazards": {"Electrical": 0.35, "Sharp Edge / Cut": 0.30, "Housekeeping / Slip": 0.25, "Ergonomic / Tool Slip": 0.10},
        "owner": "Owner_Admin",
    },
}

SHIFTS = ["A Shift (Day)", "B Shift (Evening)", "C Shift (Night)"]
SHIFT_PROBS = [0.42, 0.33, 0.25]
WORKER_TYPES = ["Contract", "Permanent"]
WORKER_PROBS = [0.64, 0.36]

HAZARD_TEMPLATES = {
    "Sharp Edge / Cut": {
        "descriptions": [
            "During {activity} in {location}, a {worker} employee came into contact with a sharp metal edge and sustained a cut injury on the {body_part}. Immediate first aid was administered.",
            "While removing burrs and adhesive residue using a cutter blade at {location}, the {worker} operator accidentally nicked their {body_part}.",
            "During component trimming with scissors at {location} ({dept}), the {worker} worker's {body_part} contacted the sharp cutting edge resulting in a minor laceration.",
            "While changing blades on the cutting unit at {location}, a {worker} technician sustained a cut on the {body_part} due to exposed sharp blade edges.",
        ],
        "causes": [
            "Inadequate administrative controls and missing cut-resistant gloves during sharp-edge handling.",
            "Improper hand positioning and unsafe cutter blade usage without approved safety knife.",
            "Exposed sharp component edges not labeled or guarded during manual handling.",
        ],
        "capas": [
            "Mandate ANSI Level A4 cut-resistant gloves, replace open cutter blades with spring-retractable safety knives, and display sharp-edge caution signage.",
            "Conduct refresher training on safe sharp-tool handling and introduce dedicated cutting jigs/fixtures.",
        ],
        "severity_bias": -0.35,
    },
    "Electrical": {
        "descriptions": [
            "Overheating of a sensing cable inside the cable tray near {location} caused insulation damage, smoke, and minor sparking. ABC fire extinguisher was used immediately.",
            "An electrical short circuit occurred at the distribution switchboard in {location}, causing melting of the socket assembly and tripping the breaker.",
            "An unsafe electrical condition was observed at {location} where the external start push button failed due to a faulty timer relay, risking panel exposure.",
            "Loose terminal connection in the control panel at {location} ({dept}) triggered thermal arcing and smoke detector activation; power was isolated immediately.",
        ],
        "causes": [
            "Incorrect MCB rating selection and lack of periodic thermal scanning of panels and cable trays.",
            "Faulty timer relay and unsegregated power/control cables inside fixed cable tray.",
            "Insulation degradation due to overheating and delayed preventive electrical inspection.",
        ],
        "capas": [
            "Replace damaged cables and faulty relays, segregate cables in trays, verify MCB ratings, and institute quarterly thermography inspections.",
            "Enforce LOTO procedure, restore external interlock push buttons, and audit all plant DBs and panels.",
        ],
        "severity_bias": 0.45,
    },
    "Machine Guarding": {
        "descriptions": [
            "During material discharge at {location} ({dept}), a {worker} operator reached near the rotating screw mechanism after bypassing the guard, sustaining a {body_part} injury.",
            "The trolley at {location} moved past its stopper limit due to a proximity sensor malfunction, creating a pinch-point hazard in the aisle.",
            "While clearing a jam on the conveyor line at {location} without isolating power, the {worker} operator's {body_part} was caught near the roller pinch point.",
            "An interlocked safety guard on the press machine at {location} was found bypassed during {shift}, exposing moving dies.",
        ],
        "causes": [
            "Operator bypassed protective machine guard while rotating components were energized.",
            "Proximity sensor malfunction combined with absence of secondary mechanical stopper.",
            "Failure to follow Lockout-Tagout (LOTO) before clearing machine jam.",
        ],
        "capas": [
            "Install tamper-proof interlocked guards, add mechanical hard stoppers, and enforce strict LOTO verification before any intervention.",
            "Conduct machine guarding risk assessment (HIRA), add pinch-point signage, and retrain all operators.",
        ],
        "severity_bias": 0.85,
    },
    "Material Handling / Vehicle": {
        "descriptions": [
            "While operating a stacker in {location}, the {worker} driver struck an overhead rack because forks were not lowered to safe travel height, causing stacker tilt.",
            "During vehicle reversing at {location} ({dept}) without a spotter, the rear of the truck impacted the staircase safety railing causing structural damage.",
            "While tightening a lashing belt after loading at {location}, the belt slipped under excessive tension and recoiled, striking the {worker} driver near the face.",
            "Unsecured pallet load shifted during forklift turn at {location}, dropping cartons onto the pedestrian walkway; no personnel were struck.",
        ],
        "causes": [
            "Failure to lower stacker forks to prescribed travel height and inadequate aisle visibility.",
            "Vehicle reversing performed without a trained banksman/spotter and weak dock traffic controls.",
            "Lack of formal SOP and awareness training for drivers on safe lashing belt tensioning.",
        ],
        "capas": [
            "Deploy trained banksmen for all reversing operations, paint dock visibility markings, and restrict stacker operation to certified operators.",
            "Establish load-securing SOP, inspect lashing belts pre-use, and conduct quarterly MHE competency assessments.",
        ],
        "severity_bias": 0.40,
    },
    "Chemical / Fumes": {
        "descriptions": [
            "During raw material charging at {location} ({dept}), amine fumes escaped from the vessel lid and activated the smoke alarm; area was evacuated promptly.",
            "Minor chemical splash occurred while transferring solvent into a mixing drum at {location} without a closed charging hopper.",
            "Elevated vapor odor was reported near {location} due to a clogged local exhaust ventilation (LEV) duct during batch scale-up.",
        ],
        "causes": [
            "Absence of dedicated closed charging hopper and insufficient local exhaust ventilation (LEV).",
            "Improper PPE selection and clogged fume extraction filter during chemical transfer.",
        ],
        "capas": [
            "Install dedicated charging hopper with spot fume extraction, review HIRA/OCP/MSDS requirements, and enforce chemical splash goggles & respirators.",
            "Add LEV airflow checks to weekly preventive maintenance checklist.",
        ],
        "severity_bias": 0.30,
    },
    "Thermal / Hot Surface": {
        "descriptions": [
            "Smoke was noticed from the oil heating unit at {location} ({dept}) due to uncontrolled bypass valve recirculation and blocked top-up ventilation.",
            "During mold changeover at {location}, a {worker} operator brushed against an uninsulated heated platen and sustained a minor burn on the {body_part}.",
            "Over-temperature alarm triggered on the oven zone at {location} after a thermocouple drift; machine was safely shut down for maintenance.",
        ],
        "causes": [
            "Continuous bypass valve operation and dust-blocked air ventilation causing abnormal heat buildup.",
            "Missing thermal insulation jacket and lack of heat-resistant gloves during changeover.",
        ],
        "capas": [
            "Clean ventilation paths, rectify bypass valve controls, and add thermal insulation covers with hot-surface warning labels.",
            "Implement preventive maintenance schedule for heating circuits, relief valves, and temperature sensors.",
        ],
        "severity_bias": 0.35,
    },
    "Ergonomic / Tool Slip": {
        "descriptions": [
            "During die removal at {location} ({dept}), a ring spanner slipped due to awkward posture, causing the {worker} operator to strike against the machine frame.",
            "While manually lifting a heavy fixture at {location}, a {worker} worker experienced lower back strain due to non-use of lifting trolley.",
            "Worn-out hand wrench slipped during bolt tightening at {location}, causing a minor bruise on the {worker} technician's {body_part}.",
        ],
        "causes": [
            "Wrong ergonomic posture and use of improper/worn manual spanner instead of pneumatic ratchet.",
            "Manual handling of heavy die components without mechanical lifting aid.",
        ],
        "capas": [
            "Provide calibrated pneumatic/ratchet spanners, deploy hydraulic die-lifting carts, and conduct ergonomic posture training.",
            "Inspect hand tools monthly and remove worn wrenches from shop floor.",
        ],
        "severity_bias": -0.15,
    },
    "Housekeeping / Slip": {
        "descriptions": [
            "A {worker} employee slipped on a minor oil drip near the walkway at {location} ({dept}); no serious injury occurred.",
            "Stacked packaging scrap obstructed the emergency walkway at {location}, creating a trip hazard during shift handover.",
            "Wet floor near the {location} utility entrance without caution cone led to a near-miss slip during {shift}.",
        ],
        "causes": [
            "Oil leak from hydraulic line not contained with drip tray and delayed 5S housekeeping.",
            "Improper scrap staging in marked pedestrian aisle.",
        ],
        "capas": [
            "Install drip trays, repair hydraulic seal leak, enforce shift-end 5S audits, and keep pedestrian aisles clear.",
            "Place wet-floor signage immediately and include housekeeping verification in supervisor rounds.",
        ],
        "severity_bias": -0.45,
    },
}

ACTIVITIES = ["material loading", "burr inspection", "blade changeover", "line cleaning", "component trimming", "unloading"]
BODY_PARTS = ["left index finger", "right ring finger", "left palm", "right forearm", "elbow", "right hand fingers"]

TRAINING_TOPICS = [
    ("Fire Fighting Training", "Classroom Training", 1.0),
    ("Near Miss Awareness & Reporting", "Classroom Training", 0.5),
    ("Work Permit System & LOTO", "Classroom Training", 1.0),
    ("Safe Handling of Sharp Edges & Blades", "Toolbox Talk", 0.5),
    ("Electrical Safety & Panel Inspection", "Classroom Training", 1.0),
    ("Machine Guarding & Pinch Point Safety", "On-the-Job Training", 0.75),
    ("Forklift & Stacker Defensive Operation", "On-the-Job Training", 1.5),
    ("Chemical Handling, MSDS & Spill Control", "Classroom Training", 1.0),
    ("Emergency Evacuation Mock Drill", "Mock Drill", 1.0),
    ("Ergonomics & Safe Tool Selection", "Toolbox Talk", 0.5),
]
TRAINERS = ["Trainer_A", "Trainer_B", "Trainer_C", "Trainer_D"]
SEVERITY_LEVELS = ["Near Miss", "No Severity", "Low Severity", "Medium Severity", "High Severity"]


def _softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - np.max(logits))
    return e / e.sum()


def generate_trainings(
    n_rows: int = 360,
    start_date: dt.date = dt.date(2024, 4, 1),
    end_date: dt.date = dt.date(2026, 12, 4),
    start_sr: int = 1,
    seed: int | None = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dept_names = list(DEPARTMENTS.keys())
    dept_weights = np.array([DEPARTMENTS[d]["weight"] for d in dept_names])
    dept_weights /= dept_weights.sum()

    total_days = max(1, (end_date - start_date).days)
    records = []
    for i in range(n_rows):
        offset = int(rng.integers(0, total_days + 1))
        tdate = start_date + dt.timedelta(days=offset)
        topic, ttype, dur = TRAINING_TOPICS[int(rng.integers(0, len(TRAINING_TOPICS)))]
        dept = str(rng.choice(dept_names, p=dept_weights))
        trainer = str(rng.choice(TRAINERS))
        participants = int(rng.integers(10, 56))
        duration = float(round(dur * rng.choice([0.75, 1.0, 1.0, 1.25]), 2))
        man_hours = round(participants * duration, 2)
        records.append({
            "Sr_No": start_sr + i,
            "Training_Date": tdate.isoformat(),
            "Month": tdate.strftime("%B"),
            "Dept": dept,
            "Training_Type": ttype,
            "Training_Topic": topic,
            "Trainer_Name": trainer,
            "Participants_Attended": participants,
            "Duration_Hrs": duration,
            "Training_Man_Hours": man_hours,
        })
    df = pd.DataFrame(records).sort_values("Training_Date").reset_index(drop=True)
    df["Sr_No"] = range(start_sr, start_sr + len(df))
    return df


def _recent_training_hours(trainings_df: pd.DataFrame, dept: str, ref_date: dt.date, window_days: int = 45) -> float:
    if trainings_df.empty:
        return 0.0
    t_dates = pd.to_datetime(trainings_df["Training_Date"]).dt.date
    mask = (
        (trainings_df["Dept"] == dept)
        & (t_dates <= ref_date)
        & (t_dates >= ref_date - dt.timedelta(days=window_days))
    )
    return float(trainings_df.loc[mask, "Training_Man_Hours"].sum())


def generate_incidents(
    n_rows: int = 2200,
    trainings_df: pd.DataFrame | None = None,
    start_date: dt.date = dt.date(2024, 4, 1),
    end_date: dt.date = dt.date(2026, 12, 4),
    start_sr: int = 1,
    seed: int | None = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dept_names = list(DEPARTMENTS.keys())
    dept_weights = np.array([DEPARTMENTS[d]["weight"] for d in dept_names])
    dept_weights /= dept_weights.sum()

    # Pre-index training hours by (dept, year-month) for fast vectorized lookup
    trn_lookup: dict[tuple[str, str], float] = {}
    if trainings_df is not None and not trainings_df.empty:
        tmp = trainings_df.copy()
        tmp["YM"] = pd.to_datetime(tmp["Training_Date"]).dt.strftime("%Y-%m")
        for (d, ym), val in tmp.groupby(["Dept", "YM"])["Training_Man_Hours"].sum().items():
            trn_lookup[(str(d), str(ym))] = float(val)

    total_days = max(1, (end_date - start_date).days)
    records = []
    for i in range(n_rows):
        offset = int(rng.integers(0, total_days + 1))
        inc_date = start_date + dt.timedelta(days=offset)
        ym = inc_date.strftime("%Y-%m")
        prev_ym = (inc_date.replace(day=1) - dt.timedelta(days=1)).strftime("%Y-%m")

        dept = str(rng.choice(dept_names, p=dept_weights))
        d_info = DEPARTMENTS[dept]
        location = str(rng.choice(d_info["locations"]))
        shift = str(rng.choice(SHIFTS, p=SHIFT_PROBS))
        worker_type = str(rng.choice(WORKER_TYPES, p=WORKER_PROBS))
        experience_months = int(rng.integers(1, 36)) if worker_type == "Contract" else int(rng.integers(12, 120))
        overtime_hrs = float(round(rng.choice([0.0, 0.0, 1.0, 2.0, 3.0, 4.0], p=[0.45, 0.15, 0.15, 0.12, 0.08, 0.05]), 1))
        ppe_compliance = int(rng.choice([1, 0], p=[0.78, 0.22]))
        recent_trn_hrs = round(trn_lookup.get((dept, ym), 0.0) + 0.6 * trn_lookup.get((dept, prev_ym), 0.0), 1)

        hazard_names = list(d_info["hazards"].keys())
        hazard_probs = np.array(list(d_info["hazards"].values()))
        hazard_probs /= hazard_probs.sum()
        hazard_type = str(rng.choice(hazard_names, p=hazard_probs))
        h_tmpl = HAZARD_TEMPLATES[hazard_type]

        # Domain-grounded latent risk score -> drives Severity probabilities
        risk_score = (
            1.4 * d_info["base_risk"]
            + 1.6 * h_tmpl["severity_bias"]
            + (1.05 if shift == "C Shift (Night)" else (0.35 if shift == "B Shift (Evening)" else -0.35))
            + (0.95 if worker_type == "Contract" and experience_months < 6 else 0.0)
            + (1.35 if ppe_compliance == 0 else -0.40)
            + 0.35 * overtime_hrs
            - 0.016 * min(recent_trn_hrs, 120.0)
            + rng.normal(0, 0.45)
        )

        # Ordered threshold mapping to 5 severity classes (clean, realistic ML signal)
        if risk_score < 0.75:
            severity = "Near Miss"
        elif risk_score < 1.85:
            severity = "No Severity"
        elif risk_score < 2.95:
            severity = "Low Severity"
        elif risk_score < 4.05:
            severity = "Medium Severity"
        else:
            severity = "High Severity"
        sev_idx = SEVERITY_LEVELS.index(severity)

        # Realistic text fields
        desc = str(rng.choice(h_tmpl["descriptions"])).format(
            activity=rng.choice(ACTIVITIES),
            location=location,
            worker=worker_type.lower(),
            body_part=rng.choice(BODY_PARTS),
            dept=dept,
            shift=shift,
        )
        cause = str(rng.choice(h_tmpl["causes"]))
        capa = str(rng.choice(h_tmpl["capas"]))

        # Target date & Closure Delay modeling (gives strong, realistic ML signal!)
        target_days = int({0: 14, 1: 14, 2: 21, 3: 30, 4: 45}[sev_idx])
        target_date = inc_date + dt.timedelta(days=target_days)
        report_submitted = str(rng.choice(["Submitted", "Not Submitted"], p=[0.62, 0.38]))

        # Latent delay tendency
        delay_logit = (
            -1.45
            + 0.85 * sev_idx
            + (1.65 if report_submitted == "Not Submitted" else -0.85)
            + (0.85 if hazard_type in ("Electrical", "Machine Guarding") else 0.0)
            + (0.55 if dept in ("Baffle", "Insulation", "Fiber") else -0.25)
            - 0.012 * min(recent_trn_hrs, 120.0)
            + rng.normal(0, 0.55)
        )
        prob_delayed = float(1.0 / (1.0 + np.exp(-delay_logit)))
        is_delayed = int(rng.random() < prob_delayed)

        days_since_inc = (end_date - inc_date).days
        if days_since_inc < 12 and rng.random() < 0.75:
            status = "Open"
            closing_date = ""
            days_to_close = np.nan
        else:
            if is_delayed:
                actual_days = int(target_days + rng.integers(3, 32))
            else:
                actual_days = int(max(1, target_days - rng.integers(1, max(2, target_days - 2))))
            if inc_date + dt.timedelta(days=actual_days) > end_date:
                status = "Open"
                closing_date = ""
                days_to_close = np.nan
            else:
                status = "Closed"
                closing_date = (inc_date + dt.timedelta(days=actual_days)).isoformat()
                days_to_close = actual_days

        records.append({
            "Sr_No": start_sr + i,
            "Date": inc_date.isoformat(),
            "Category": severity,
            "Hazard_Type": hazard_type,
            "Dept": dept,
            "Location": location,
            "Shift": shift,
            "Worker_Type": worker_type,
            "Experience_Months": experience_months,
            "Overtime_Hrs": overtime_hrs,
            "PPE_Compliance": ppe_compliance,
            "Recent_Dept_Training_Hrs": recent_trn_hrs,
            "Description": desc,
            "Cause": cause,
            "Corrective_Action": capa,
            "Responsibility": d_info["owner"],
            "Target_Days": target_days,
            "Target_Date": target_date.isoformat(),
            "Closing_Date": closing_date,
            "Days_to_Close": days_to_close,
            "Closure_Delayed": is_delayed,
            "Status": status,
            "Report_Status": report_submitted,
        })

    df = pd.DataFrame(records).sort_values("Date").reset_index(drop=True)
    df["Sr_No"] = range(start_sr, start_sr + len(df))
    return df


def generate_observations(
    n_rows: int = 3000,
    start_date: dt.date = dt.date(2024, 4, 1),
    end_date: dt.date = dt.date(2026, 12, 4),
    start_sr: int = 1,
    seed: int | None = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dept_names = list(DEPARTMENTS.keys())
    dept_weights = np.array([DEPARTMENTS[d]["weight"] for d in dept_names])
    dept_weights /= dept_weights.sum()

    obs_types = ["Unsafe Condition", "Unsafe Act", "Positive Safety Observation"]
    risk_ratings = ["Low", "Medium", "High"]

    total_days = max(1, (end_date - start_date).days)
    records = []
    for i in range(n_rows):
        offset = int(rng.integers(0, total_days + 1))
        odate = start_date + dt.timedelta(days=offset)
        dept = str(rng.choice(dept_names, p=dept_weights))
        d_info = DEPARTMENTS[dept]
        hazard_names = list(d_info["hazards"].keys())
        hazard_probs = np.array(list(d_info["hazards"].values()))
        hazard_probs /= hazard_probs.sum()
        hazard_type = str(rng.choice(hazard_names, p=hazard_probs))
        otype = str(rng.choice(obs_types, p=[0.56, 0.34, 0.10]))
        risk = str(rng.choice(risk_ratings, p=[0.48, 0.37, 0.15]))
        status = str(rng.choice(["Closed", "Open"], p=[0.80, 0.20]))
        records.append({
            "Obs_No": start_sr + i,
            "Date": odate.isoformat(),
            "Dept": dept,
            "Location": str(rng.choice(d_info["locations"])),
            "Observation_Type": otype,
            "Hazard_Type": hazard_type,
            "Risk_Rating": risk,
            "Status": status,
        })
    df = pd.DataFrame(records).sort_values("Date").reset_index(drop=True)
    df["Obs_No"] = range(start_sr, start_sr + len(df))
    return df


def generate_initial_datasets(
    n_incidents: int = 2200,
    n_trainings: int = 360,
    n_observations: int = 3000,
    seed: int = 42,
) -> dict[str, int]:
    trn = generate_trainings(n_rows=n_trainings, seed=seed)
    inc = generate_incidents(n_rows=n_incidents, trainings_df=trn, seed=seed + 1)
    obs = generate_observations(n_rows=n_observations, seed=seed + 2)

    trn.to_csv(TRAININGS_CSV, index=False)
    inc.to_csv(INCIDENTS_CSV, index=False)
    obs.to_csv(OBSERVATIONS_CSV, index=False)
    return {"incidents": len(inc), "trainings": len(trn), "observations": len(obs)}


def append_live_batch(
    n_incidents: int = 3,
    n_observations: int = 6,
    n_trainings: int = 1,
    seed: int | None = None,
) -> dict[str, int]:
    """Append a fresh live synthetic batch (simulating real-time plant updates)."""
    if not (INCIDENTS_CSV.exists() and TRAININGS_CSV.exists() and OBSERVATIONS_CSV.exists()):
        generate_initial_datasets()

    inc_existing = pd.read_csv(INCIDENTS_CSV)
    trn_existing = pd.read_csv(TRAININGS_CSV)
    obs_existing = pd.read_csv(OBSERVATIONS_CSV)

    today = dt.date.today()
    recent_start = today - dt.timedelta(days=14)

    new_trn = generate_trainings(
        n_rows=n_trainings,
        start_date=recent_start,
        end_date=today,
        start_sr=int(trn_existing["Sr_No"].max()) + 1,
        seed=seed,
    )
    trn_all = pd.concat([trn_existing, new_trn], ignore_index=True)

    new_inc = generate_incidents(
        n_rows=n_incidents,
        trainings_df=trn_all,
        start_date=recent_start,
        end_date=today,
        start_sr=int(inc_existing["Sr_No"].max()) + 1,
        seed=None if seed is None else seed + 7,
    )
    inc_all = pd.concat([inc_existing, new_inc], ignore_index=True)

    new_obs = generate_observations(
        n_rows=n_observations,
        start_date=recent_start,
        end_date=today,
        start_sr=int(obs_existing["Obs_No"].max()) + 1,
        seed=None if seed is None else seed + 13,
    )
    obs_all = pd.concat([obs_existing, new_obs], ignore_index=True)

    trn_all.to_csv(TRAININGS_CSV, index=False)
    inc_all.to_csv(INCIDENTS_CSV, index=False)
    obs_all.to_csv(OBSERVATIONS_CSV, index=False)

    return {
        "added_incidents": len(new_inc),
        "added_observations": len(new_obs),
        "added_trainings": len(new_trn),
        "total_incidents": len(inc_all),
        "total_observations": len(obs_all),
        "total_trainings": len(trn_all),
    }


if __name__ == "__main__":
    counts = generate_initial_datasets()
    print(f"Generated synthetic EHS datasets in {DATA_DIR}: {counts}")
