import logging

from coldstress.config import load_config
from coldstress.finalize import finalize_model
from coldstress.thresholds import main as run_thresholds
from coldstress.train import main as run_comparison

logger = logging.getLogger(__name__)


# Reproduce the complete training and evaluation workflow.
def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    cfg = load_config()

    logger.info("Stage 1: Model and baseline comparison")
    run_comparison()

    logger.info("Stage 2: Decision threshold comparison")
    run_thresholds()

    logger.info("Stage 3: Train and evaluate the selected model")
    final_results = finalize_model(cfg)

    print("\nComplete training workflow finished successfully.")
    print("Validation reports regenerated.")
    print("Experiment history recorded.")
    print(f"New model version: {final_results['version']}")
    print("Previous model versions preserved.")


if __name__ == "__main__":
    main()
