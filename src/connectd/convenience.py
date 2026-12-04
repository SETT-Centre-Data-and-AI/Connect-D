from pathlib import Path

from pandas import DataFrame

from connectd.dataset import Dataset


def create_dataset(
    data: str | Path | dict[str, DataFrame], import_data: bool = True
) -> Dataset:
    """Build a Dataset from a path (file/dir of files) or dictionary of {name:
    DataFrame}.

    Args:
        data (str | Path | dict[str, DataFrame]): Path to file or directory of files,
            or dictionary of existing DataFrame objects {name: DataFrame}.
        import_data (bool, optional): Whether to import the data immediately after
            creating the dataset. Increases validation speed, but RAM trade-off.
            Defaults to True.

    Returns:
        Dataset: Connect-D Dataset object
    """
    dataset = Dataset.create_from(dataset=data, import_data=import_data)

    return dataset
