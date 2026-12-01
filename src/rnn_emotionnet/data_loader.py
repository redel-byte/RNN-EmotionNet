import pandas as pd
from datasets import load_dataset
from .config import RAW_DATA_PATH, DATA_PATH

def load_data(data_files:list):
    if all((RAW_DATA_PATH / file).is_file() for file in data_files):
        train = pd.read_csv(r"C:\Users\Youcode\Documents\DEV_AI\sprint_1\RNN EmotionNet\data\raw\train_split.csv", encoding="utf-8")
        validation = pd.read_csv(r"C:\Users\Youcode\Documents\DEV_AI\sprint_1\RNN EmotionNet\data\raw\validation_split.csv", encoding="utf-8")
        test = pd.read_csv(r"C:\Users\Youcode\Documents\DEV_AI\sprint_1\RNN EmotionNet\data\raw\test_split.csv", encoding="utf-8")
    else:
        dataset = load_dataset('dair-ai/emotion')
        train = dataset["train"].to_pandas()
        validation = dataset["validation"].to_pandas()
        test = dataset["test"].to_pandas()

        train.to_csv(RAW_DATA_PATH / "train_split.csv",index=False,encoding="utf-8")
        validation.to_csv(RAW_DATA_PATH / "validation_split.csv",index=False,encoding="utf-8")
        test.to_csv(RAW_DATA_PATH / "test_split.csv",index=False,encoding="utf-8")
    return train, validation, test

def load_clean_data()->tuple:
    processed_dir = DATA_PATH / "processed"
    return (
        pd.read_csv(processed_dir / "train.csv"),
        pd.read_csv(processed_dir / "validation.csv"),
        pd.read_csv(processed_dir / "test.csv"),
    )

if __name__ == "__main__":
    load_data(["train_split.csv","validation_split.csv","test_split.csv"])

