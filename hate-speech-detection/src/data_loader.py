"""
Data Loading Module for Hate Speech Detection
JIIT Noida B.Tech Project

This module handles loading real datasets from various sources:
- Kaggle Hate Speech and Offensive Language Dataset
- Twitter Hate Speech Dataset
- Other publicly available datasets

Supports automatic download and preprocessing of datasets.
"""

import os
import logging
import pandas as pd
import numpy as np
from typing import Tuple, Optional, Dict
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """
    Class to load and prepare hate speech datasets.
    """

    def __init__(self, data_dir: str = 'data'):
        """
        Initialize DataLoader.

        Args:
            data_dir: Directory to store datasets
        """
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

    def download_kaggle_dataset(
        self,
        dataset_name: str = 'mrmorj/hate-speech-and-offensive-language-dataset',
        force_download: bool = False
    ) -> str:
        """
        Download dataset from Kaggle using Kaggle API.

        Args:
            dataset_name: Kaggle dataset identifier
            force_download: Force re-download even if exists

        Returns:
            Path to downloaded dataset directory
        """
        logger.info(f"Downloading dataset: {dataset_name}")

        dataset_path = os.path.join(self.data_dir, 'kaggle_hate_speech')

        # Check if already exists
        if os.path.exists(dataset_path) and not force_download:
            logger.info(f"Dataset already exists at {dataset_path}")
            return dataset_path

        try:
            import kaggle

            # Download dataset
            kaggle.api.dataset_download_files(
                dataset_name,
                path=dataset_path,
                unzip=True
            )

            logger.info(f"Dataset downloaded to {dataset_path}")
            return dataset_path

        except Exception as e:
            logger.error(f"Error downloading dataset: {e}")
            logger.info(
                "\nTo download datasets from Kaggle:\n"
                "1. Create a Kaggle account at https://www.kaggle.com\n"
                "2. Go to Account settings and create API token\n"
                "3. Place kaggle.json in ~/.kaggle/ directory\n"
                "4. Or manually download from: "
                f"https://www.kaggle.com/datasets/{dataset_name}\n"
            )
            return None

    def load_hate_speech_offensive_language_dataset(
        self,
        file_path: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Load the Hate Speech and Offensive Language Dataset.

        Dataset contains tweets labeled as:
        0 - hate speech
        1 - offensive language
        2 - neither

        Args:
            file_path: Path to the CSV file (if already downloaded)

        Returns:
            DataFrame with text and labels
        """
        logger.info("Loading Hate Speech and Offensive Language Dataset...")

        if file_path is None:
            # Try to download from Kaggle
            dataset_dir = self.download_kaggle_dataset()
            if dataset_dir:
                # Look for CSV file in downloaded directory
                csv_files = [f for f in os.listdir(dataset_dir) if f.endswith('.csv')]
                if csv_files:
                    file_path = os.path.join(dataset_dir, csv_files[0])

        if file_path is None or not os.path.exists(file_path):
            logger.error(
                "Dataset file not found. Please download manually from:\n"
                "https://www.kaggle.com/datasets/mrmorj/hate-speech-and-offensive-language-dataset\n"
                "and place it in the data/ directory."
            )
            return None

        # Load dataset
        df = pd.read_csv(file_path)

        logger.info(f"Loaded {len(df)} samples")
        logger.info(f"Columns: {df.columns.tolist()}")

        # The dataset typically has columns: 'class', 'tweet'
        # or 'label', 'text' or similar variations
        # Let's standardize the column names

        # Detect text column
        text_columns = ['tweet', 'text', 'comment', 'message']
        text_col = None
        for col in text_columns:
            if col in df.columns:
                text_col = col
                break

        # Detect label column
        label_columns = ['class', 'label', 'category']
        label_col = None
        for col in label_columns:
            if col in df.columns:
                label_col = col
                break

        if text_col is None or label_col is None:
            logger.warning(f"Could not auto-detect columns. Available: {df.columns.tolist()}")
            logger.info("Please specify the text and label columns manually.")
            return df

        # Standardize column names
        df_clean = pd.DataFrame({
            'text': df[text_col],
            'label': df[label_col]
        })

        # Remove any missing values
        df_clean = df_clean.dropna()

        # Log class distribution
        logger.info("\nClass distribution:")
        logger.info(df_clean['label'].value_counts().to_dict())

        return df_clean

    def load_from_csv(
        self,
        file_path: str,
        text_column: str = 'text',
        label_column: str = 'label'
    ) -> pd.DataFrame:
        """
        Load dataset from a CSV file with custom column names.

        Args:
            file_path: Path to CSV file
            text_column: Name of text column
            label_column: Name of label column

        Returns:
            DataFrame with standardized columns
        """
        logger.info(f"Loading dataset from {file_path}...")

        if not os.path.exists(file_path):
            logger.error(f"File not found: {file_path}")
            return None

        df = pd.read_csv(file_path)

        if text_column not in df.columns or label_column not in df.columns:
            logger.error(
                f"Columns '{text_column}' or '{label_column}' not found. "
                f"Available columns: {df.columns.tolist()}"
            )
            return None

        # Standardize column names
        df_clean = pd.DataFrame({
            'text': df[text_column],
            'label': df[label_column]
        })

        # Remove missing values
        df_clean = df_clean.dropna()

        logger.info(f"Loaded {len(df_clean)} samples")
        logger.info(f"Class distribution:\n{df_clean['label'].value_counts().to_dict()}")

        return df_clean

    def create_sample_dataset(self, n_samples: int = 300) -> pd.DataFrame:
        """
        Create a small sample dataset for testing purposes.

        Args:
            n_samples: Number of samples per class

        Returns:
            DataFrame with sample data
        """
        logger.warning("Creating sample dataset for demonstration purposes.")
        logger.warning("For production, please use real datasets!")

        hate_speech_samples = [
            "I hate all these stupid people they should die",
            "You are such a worthless piece of trash",
            "Kill yourself nobody wants you here",
            "I despise your kind get out of here",
            "You're disgusting and I wish you were dead",
            "Your kind of people are ruining everything",
            "I hate when people like you exist",
            "Go back to where you came from",
            "You all deserve to be punished",
            "Pathetic losers all of you",
        ] * (n_samples // 10)

        offensive_samples = [
            "Damn this is so annoying",
            "What the hell is wrong with you",
            "This is fucking ridiculous",
            "Shut up you idiot",
            "Stop being such a jerk",
            "This sucks badly",
            "Are you stupid or something",
            "Get lost nobody cares",
            "What a waste of time",
            "Stop bothering me dammit",
        ] * (n_samples // 10)

        neutral_samples = [
            "Have a wonderful day everyone!",
            "This is really helpful thank you",
            "Great work I appreciate your effort",
            "Looking forward to seeing you soon",
            "Such a beautiful morning today",
            "Thank you for your kindness",
            "I really enjoy spending time here",
            "You did an amazing job",
            "Hope you have a great weekend",
            "This community is so supportive",
        ] * (n_samples // 10)

        # Create DataFrame
        df = pd.DataFrame({
            'text': hate_speech_samples + offensive_samples + neutral_samples,
            'label': [0] * len(hate_speech_samples) +
                     [1] * len(offensive_samples) +
                     [2] * len(neutral_samples)
        })

        # Shuffle
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

        logger.info(f"Created sample dataset with {len(df)} samples")

        return df

    def split_dataset(
        self,
        df: pd.DataFrame,
        train_size: float = 0.8,
        random_state: int = 42,
        stratify: bool = True
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split dataset into training and testing sets.

        Args:
            df: Input DataFrame
            train_size: Proportion of training data
            random_state: Random seed
            stratify: Whether to stratify by labels

        Returns:
            Tuple of (train_df, test_df)
        """
        from sklearn.model_selection import train_test_split

        if stratify:
            train_df, test_df = train_test_split(
                df,
                train_size=train_size,
                random_state=random_state,
                stratify=df['label']
            )
        else:
            train_df, test_df = train_test_split(
                df,
                train_size=train_size,
                random_state=random_state
            )

        logger.info(f"Train set: {len(train_df)} samples")
        logger.info(f"Test set: {len(test_df)} samples")

        return train_df, test_df

    def get_dataset_statistics(self, df: pd.DataFrame) -> Dict:
        """
        Get comprehensive statistics about the dataset.

        Args:
            df: Input DataFrame

        Returns:
            Dictionary containing statistics
        """
        stats = {
            'total_samples': len(df),
            'class_distribution': df['label'].value_counts().to_dict(),
            'class_percentages': (df['label'].value_counts(normalize=True) * 100).to_dict(),
            'avg_text_length': df['text'].str.len().mean(),
            'median_text_length': df['text'].str.len().median(),
            'max_text_length': df['text'].str.len().max(),
            'min_text_length': df['text'].str.len().min(),
            'avg_word_count': df['text'].str.split().str.len().mean(),
            'missing_values': df.isnull().sum().to_dict()
        }

        return stats

    def print_dataset_info(self, df: pd.DataFrame):
        """
        Print detailed information about the dataset.

        Args:
            df: Input DataFrame
        """
        stats = self.get_dataset_statistics(df)

        print("\n" + "=" * 80)
        print("DATASET INFORMATION")
        print("=" * 80)

        print(f"\nTotal Samples: {stats['total_samples']}")

        print("\nClass Distribution:")
        for label, count in stats['class_distribution'].items():
            percentage = stats['class_percentages'][label]
            label_name = ['Hate Speech', 'Offensive Language', 'Neutral'][int(label)]
            print(f"  {label_name} ({label}): {count} samples ({percentage:.2f}%)")

        print("\nText Statistics:")
        print(f"  Average Length: {stats['avg_text_length']:.2f} characters")
        print(f"  Median Length: {stats['median_text_length']:.2f} characters")
        print(f"  Max Length: {stats['max_text_length']} characters")
        print(f"  Min Length: {stats['min_text_length']} characters")
        print(f"  Average Word Count: {stats['avg_word_count']:.2f} words")

        print("\nSample Texts:")
        for label in df['label'].unique():
            label_name = ['Hate Speech', 'Offensive Language', 'Neutral'][int(label)]
            sample = df[df['label'] == label].iloc[0]['text']
            print(f"  {label_name}: \"{sample[:80]}...\"")

        print("\n" + "=" * 80)


def main():
    """
    Example usage of DataLoader.
    """
    print("=" * 80)
    print("Data Loader Example")
    print("=" * 80)

    # Initialize data loader
    loader = DataLoader()

    # Try to load real dataset
    print("\nAttempting to load real dataset...")
    df = loader.load_hate_speech_offensive_language_dataset()

    # If real dataset not available, create sample dataset
    if df is None or len(df) == 0:
        print("\nReal dataset not available. Creating sample dataset...")
        df = loader.create_sample_dataset()

    # Print dataset information
    loader.print_dataset_info(df)

    # Split dataset
    print("\nSplitting dataset...")
    train_df, test_df = loader.split_dataset(df)

    print(f"\nTrain set size: {len(train_df)}")
    print(f"Test set size: {len(test_df)}")


if __name__ == "__main__":
    main()
