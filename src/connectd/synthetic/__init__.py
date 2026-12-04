from connectd.config import PATH_SYNTHETIC
from connectd.convenience import create_dataset as __create_dataset
from connectd.dataset import Dataset


def create_synthetic_dataset(import_data: bool = True) -> Dataset:
    """Create a dataset from the maintained synthetic test data."""
    return __create_dataset(data=PATH_SYNTHETIC, import_data=import_data)
