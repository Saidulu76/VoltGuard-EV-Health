# EV Battery Health Predictor

This project provides a simple demo Streamlit app to predict electric vehicle battery health (%) from telemetry.

## What I fixed / finalized
- Rewrote `app/streamlit_app.py` (previous file was corrupted) to:
  - Load the pre-trained model `model/battery_health_model.pkl`
  - Allow manual input and CSV upload for batch predictions
  - Provide downloadable CSV with predictions
  - Validate required columns before prediction
- Ensured model loads and predictions work with expected features:
  `mileage_km, avg_temp_c, charge_cycles, fast_charges_pct, avg_soc_pct`
- Updated `requirements.txt` and this README with run instructions.

## Run locally (recommended)
1. Create a Python virtual environment and activate it.
2. Install dependencies:
```bash
pip install -r requirements.txt
```
3. From the project root run:
```bash
streamlit run app/streamlit_app.py
```
4. The app will open in your browser (default at http://localhost:8501).

## Notes
- The included model is a demo RandomForest saved at `model/battery_health_model.pkl`.
- If you want natural-language summaries via OpenAI, set the `OPENAI_API_KEY` environment variable before launching the app. The app will use it if present.

## Project contents
- `app/streamlit_app.py` — Streamlit application (updated).
- `data/` — sample/specs CSV files.
- `model/` — pre-trained model `.pkl`.
- `train/` — training scripts (may reference different sample filenames; included for reference).

