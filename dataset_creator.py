import pandas as pd
import json
import os


def create_evaluation_dataset():
    df = pd.read_csv(os.path.join(os.getcwd(), 'dataset/backup/langfuse_translations.csv'))
    df_unique = df.drop_duplicates(subset=['thai'])
    result = [{'thai': row['thai'], 'english': ''} for _, row in df_unique.iterrows()]
    with open(os.path.join(os.getcwd(), 'dataset/backup/langfuse_evaluation_dataset.json'), 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    create_evaluation_dataset()