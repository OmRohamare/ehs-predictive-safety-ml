# EHS Predictive Safety & ML Platform

An end-to-end **Data Science, Machine Learning, and NLP platform** for Manufacturing Environmental, Health & Safety (EHS) analytics—combining **continuous synthetic data generation**, **public industrial safety benchmarks**, **real-time ML risk prediction**, and an **NLP hazard & CAPA recommendation engine**.

> *Privacy Note: Plant 1 synthetic datasets are domain-grounded simulations modeled on manufacturing EHS workflows. Any local company observation photos (`data/plant1_observations/`) are gitignored and never pushed to GitHub.*

## Key Features

- **Continuous Synthetic Data Stream:** Generates realistic manufacturing incidents, safety observations, and training sessions via the in-app **Auto-Stream** toggle, **Add Batch** button, or standalone CLI (`src/live_stream.py`).
- **Interactive Filtering:** Sidebar dropdowns for **Department**, **Year**, and **Month** (automatically switches from monthly to daily breakdown when a single month is selected).
- **Deep EHS Analytics:** Heinrich's Safety Pyramid, Hazard Pareto (80/20), Department × Shift Elevated Risk Heatmap, and 45-Day Training Man-Hours Impact analysis.
- **ML Risk Prediction:**
  - **Incident Severity Risk Classifier (`RandomForestClassifier`):** 5-class severity prediction + 0–100 Composite Safety Risk Index.
  - **CAPA Closure Delay Predictor (`GradientBoostingClassifier`):** Predicts probability of missing CAPA target dates (**~0.85 ROC-AUC**).
- **Hybrid NLP Hazard Classifier & Smart CAPA Recommender:**
  - Trained on **Plant 1 narratives + 425 multi-plant workplace accidents** from the [Kaggle IHM Stefanini Industrial Safety Database](https://www.kaggle.com/datasets/ihmstefanini/industrial-safety-and-health-analytics-database) (**~92% holdout accuracy**).
  - Cosine-similarity **NearestNeighbors** engine retrieves the top 3 most similar historical cases and recommends Corrective & Preventive Actions.
- **Multi-Plant Benchmark & Multimodal Inspector:**
  - Actual vs. Potential Accident Level escalation matrix across 12 industrial plants and 3 countries (Kaggle Stefanini).
  - Multimodal site photo & caption inspector using [Hugging Face `itssid/EHS_CUSTOM`](https://huggingface.co/datasets/itssid/EHS_CUSTOM).
  - Optional local extractor (`src/extract_plant_observations.py`) to compress embedded Before/After Excel observation photos.

## Project Structure

```text
ehs_ml_platform/
├── app.py                         # Streamlit web app (Deep Sea Blue / Foam White / Sunset Orange)
├── .streamlit/config.toml         # Native Streamlit theme configuration
├── src/
│   ├── data_generator.py          # Domain-grounded synthetic EHS generator + live batch appender
│   ├── external_datasets.py       # Loaders for Kaggle Stefanini & Hugging Face EHS_CUSTOM
│   ├── train_models.py            # Trains Severity, Closure Delay, NLP Hazard & CAPA Recommender
│   ├── live_stream.py             # Standalone background CLI synthetic data streamer
│   └── extract_plant_observations.py  # Local utility to extract & compress Excel Before/After photos
├── data/                          # Synthetic CSVs + external benchmark datasets
├── models/                        # Saved joblib ML/NLP pipelines + metrics.json
└── requirements.txt
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Regenerate synthetic data & train all models
python src/data_generator.py
python src/train_models.py

# 3. Launch the live dashboard & ML predictor
streamlit run app.py
```
