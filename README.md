# Flood Prediction System

A production-quality flood prediction system that combines rainfall, river water level, and historical flood data to predict flood risk across Indian states.

## Data Sources

- **Rainfall**: India Meteorological Department (IMD) - https://mausam.imd.gov.in
- **River Levels**: Central Water Commission (CWC) - https://cwc.gov.in
- **Flood Events**: IFI-Impacts Flood Dataset (Zenodo) - https://zenodo.org/records/16994648

## Project Structure

```
/data
  rainfall_data.csv
  river_level_data.csv
  flood_events.csv
  merged_flood_dataset.csv

/scripts
  fetch_rainfall_data.py
  fetch_river_data.py
  fetch_flood_events.py
  preprocess_data.py
  merge_datasets.py
  run_pipeline.py

/models
  train_random_forest.py
  train_lstm.py
  predict_flood.py
  random_forest_model.pkl
  lstm_model.pkl

/utils
  data_utils.py
  scraper_utils.py

main.py
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Run Full Pipeline (fetch → clean → merge → train → predict)

```bash
python main.py --run-pipeline
```

### Display Dashboard Only (uses cached data)
```bash
python main.py
```

### Run Individual Steps

```bash
# Fetch data
python scripts/fetch_rainfall_data.py
python scripts/fetch_river_data.py
python scripts/fetch_flood_events.py

# Merge datasets
python scripts/merge_datasets.py

# Train models
python models/train_random_forest.py
python models/train_lstm.py

# Generate predictions
python models/predict_flood.py random_forest
```

## Pipeline Architecture

```
IFI Flood Dataset + Rainfall Dataset + River Water Level
                    ↓
              Merged Dataset
                    ↓
         Machine Learning Model
         (Random Forest / LSTM)
                    ↓
            Flood Prediction
```

## Error Handling

- **Network failures**: Retries with exponential backoff; falls back to cached data
- **Scraping errors**: Uses sample data when real sources fail
- **Missing data**: Handled via median/mean imputation
- **Partial downloads**: Cached datasets used as fallback

## Output

The dashboard displays:
- Latest rainfall data by state
- Latest river water levels by state
- Predicted flood risk (Flood / No Flood with probability)
- Historical flood statistics
