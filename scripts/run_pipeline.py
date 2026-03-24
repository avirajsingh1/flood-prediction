"""
Automatic Flood Prediction Data Pipeline.
Runs: 1) Download/Scrape 2) Clean 3) Merge 4) Train 5) Predict
"""

import logging
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def run_pipeline() -> bool:
    """
    Execute the full flood prediction pipeline.
    Returns True on success.
    """
    try:
        # Step 1: Download/Scrape datasets
        logger.info("=" * 50)
        logger.info("STEP 1: Fetching datasets...")
        logger.info("=" * 50)
        from scripts.fetch_rainfall_data import fetch_rainfall_data
        from scripts.fetch_river_data import fetch_river_data
        from scripts.fetch_flood_events import fetch_flood_events

        fetch_rainfall_data()
        fetch_river_data()
        fetch_flood_events()

        # Step 2 & 3: Clean and Merge
        logger.info("=" * 50)
        logger.info("STEP 2-3: Preprocessing and merging...")
        logger.info("=" * 50)
        from scripts.merge_datasets import run_merge

        run_merge()

        # Step 4: Train models
        logger.info("=" * 50)
        logger.info("STEP 4: Training ML models...")
        logger.info("=" * 50)
        from models.train_random_forest import train_random_forest
        from models.train_lstm import train_lstm

        train_random_forest()
        train_lstm()

        # Step 5: Generate predictions
        logger.info("=" * 50)
        logger.info("STEP 5: Generating predictions...")
        logger.info("=" * 50)
        from models.predict_flood import predict_for_latest

        result = predict_for_latest("random_forest")
        logger.info(f"Pipeline complete. Latest predictions for {result['latest_date']}")
        for p in result["predictions"]:
            logger.info(f"  {p['state']}: {p['flood_prediction']} ({p['flood_probability']:.2%})")

        return True

    except Exception as e:
        logger.exception(f"Pipeline failed: {e}")
        return False


if __name__ == "__main__":
    success = run_pipeline()
    sys.exit(0 if success else 1)
