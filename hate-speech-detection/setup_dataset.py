"""
Dataset Setup Script for Hate Speech Detection System
JIIT Noida B.Tech Project

This script helps download and set up real datasets for the project.
"""

import os
import sys
import argparse
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def setup_kaggle_credentials():
    """
    Guide user through setting up Kaggle API credentials.
    """
    print("\n" + "=" * 80)
    print("KAGGLE API SETUP")
    print("=" * 80)

    kaggle_dir = os.path.expanduser('~/.kaggle')
    kaggle_json = os.path.join(kaggle_dir, 'kaggle.json')

    if os.path.exists(kaggle_json):
        print("\n✓ Kaggle credentials found!")
        return True

    print("\n⚠ Kaggle credentials not found.")
    print("\nTo download datasets from Kaggle, follow these steps:")
    print("\n1. Create a Kaggle account at https://www.kaggle.com")
    print("2. Go to your Account settings: https://www.kaggle.com/settings")
    print("3. Scroll to 'API' section and click 'Create New API Token'")
    print("4. This will download kaggle.json")
    print(f"5. Move kaggle.json to: {kaggle_dir}/")
    print(f"6. Run: chmod 600 {kaggle_json} (on Linux/Mac)")

    response = input("\nHave you completed these steps? (y/n): ")

    if response.lower() == 'y':
        if os.path.exists(kaggle_json):
            print("\n✓ Credentials found!")
            return True
        else:
            print(f"\n✗ kaggle.json not found at {kaggle_json}")
            return False

    return False


def download_hate_speech_dataset():
    """
    Download the hate speech and offensive language dataset.
    """
    print("\n" + "=" * 80)
    print("DOWNLOADING HATE SPEECH DATASET")
    print("=" * 80)

    try:
        from src.data_loader import DataLoader

        loader = DataLoader()
        dataset_path = loader.download_kaggle_dataset(
            'mrmorj/hate-speech-and-offensive-language-dataset'
        )

        if dataset_path:
            print(f"\n✓ Dataset downloaded successfully to: {dataset_path}")
            return True
        else:
            print("\n✗ Failed to download dataset")
            return False

    except Exception as e:
        logger.error(f"Error downloading dataset: {e}")
        return False


def manual_download_instructions():
    """
    Provide instructions for manual dataset download.
    """
    print("\n" + "=" * 80)
    print("MANUAL DOWNLOAD INSTRUCTIONS")
    print("=" * 80)

    print("\nIf automatic download doesn't work, you can manually download datasets:")

    print("\n1. KAGGLE HATE SPEECH DATASET (Recommended)")
    print("   URL: https://www.kaggle.com/datasets/mrmorj/hate-speech-and-offensive-language-dataset")
    print("   - Download the CSV file")
    print("   - Place it in: hate-speech-detection/data/")

    print("\n2. ALTERNATIVE DATASETS:")
    print("   - Twitter Hate Speech: https://github.com/t-davidson/hate-speech-and-offensive-language")
    print("   - HateXplain: https://github.com/hate-alert/HateXplain")
    print("   - HASOC: https://hasocfire.github.io/hasoc/2021/index.html")

    print("\n3. After downloading:")
    print("   - Ensure the CSV has 'text' and 'label' columns")
    print("   - Or specify column names when loading")

    print("\n" + "=" * 80)


def verify_dataset():
    """
    Verify that dataset is available and loadable.
    """
    print("\n" + "=" * 80)
    print("VERIFYING DATASET")
    print("=" * 80)

    try:
        from src.data_loader import DataLoader

        loader = DataLoader()

        # Try to load dataset
        df = loader.load_hate_speech_offensive_language_dataset()

        if df is not None and len(df) > 0:
            print(f"\n✓ Dataset loaded successfully!")
            print(f"✓ Total samples: {len(df)}")
            print(f"✓ Classes: {df['label'].unique().tolist()}")
            return True
        else:
            print("\n✗ Could not load dataset")
            return False

    except Exception as e:
        logger.error(f"Error verifying dataset: {e}")
        return False


def main():
    """
    Main setup function.
    """
    parser = argparse.ArgumentParser(
        description='Setup datasets for Hate Speech Detection System'
    )
    parser.add_argument(
        '--skip-download',
        action='store_true',
        help='Skip automatic download and show manual instructions'
    )
    parser.add_argument(
        '--verify-only',
        action='store_true',
        help='Only verify existing dataset'
    )

    args = parser.parse_args()

    print("\n" + "=" * 80)
    print("HATE SPEECH DETECTION SYSTEM - DATASET SETUP")
    print("JIIT Noida B.Tech Project")
    print("=" * 80)

    # Verify only
    if args.verify_only:
        success = verify_dataset()
        sys.exit(0 if success else 1)

    # Skip download - show manual instructions
    if args.skip_download:
        manual_download_instructions()
        sys.exit(0)

    # Full setup process
    print("\nThis script will help you download and set up datasets for the project.")

    # Step 1: Setup Kaggle credentials
    print("\n[Step 1/3] Setting up Kaggle API credentials...")
    has_credentials = setup_kaggle_credentials()

    if not has_credentials:
        print("\n⚠ Cannot proceed with automatic download without Kaggle credentials.")
        manual_download_instructions()
        sys.exit(1)

    # Step 2: Download dataset
    print("\n[Step 2/3] Downloading dataset...")
    download_success = download_hate_speech_dataset()

    if not download_success:
        print("\n⚠ Automatic download failed.")
        manual_download_instructions()
        sys.exit(1)

    # Step 3: Verify dataset
    print("\n[Step 3/3] Verifying dataset...")
    verify_success = verify_dataset()

    if verify_success:
        print("\n" + "=" * 80)
        print("✓ SETUP COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        print("\nYou can now:")
        print("1. Run the training pipeline: python train.py")
        print("2. Explore the data: jupyter notebook notebooks/eda.ipynb")
        print("3. Launch the web app: streamlit run app/streamlit_app.py")
        print("\n" + "=" * 80)
    else:
        print("\n" + "=" * 80)
        print("✗ SETUP INCOMPLETE")
        print("=" * 80)
        print("\nPlease download the dataset manually and try again.")
        sys.exit(1)


if __name__ == "__main__":
    main()
