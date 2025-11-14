# Dataset Directory

This directory is for storing the hate speech detection datasets.

## Recommended Dataset

**Hate Speech and Offensive Language Dataset**
- **Source**: Kaggle
- **URL**: https://www.kaggle.com/datasets/mrmorj/hate-speech-and-offensive-language-dataset
- **Size**: ~25,000 tweets
- **Classes**:
  - 0: Hate Speech
  - 1: Offensive Language
  - 2: Neither (Neutral)

## How to Download

### Option 1: Automatic Download (Recommended)

Run the setup script from the project root:

```bash
python setup_dataset.py
```

This will:
1. Check for Kaggle API credentials
2. Download the dataset automatically
3. Verify the dataset is loaded correctly

### Option 2: Manual Download

1. Go to: https://www.kaggle.com/datasets/mrmorj/hate-speech-and-offensive-language-dataset
2. Click "Download" button
3. Extract the CSV file
4. Place it in this directory (`data/`)

### Option 3: Use Alternative Datasets

You can also use other hate speech datasets:

- **Twitter Hate Speech**: https://github.com/t-davidson/hate-speech-and-offensive-language
- **HateXplain**: https://github.com/hate-alert/HateXplain
- **HASOC (Hindi + English)**: https://hasocfire.github.io/hasoc/2021/index.html

Place any CSV file in this directory with columns:
- `text` or `tweet` or `comment`: The text content
- `label` or `class`: The category (0, 1, 2)

## Kaggle API Setup

To use automatic download, you need Kaggle API credentials:

1. Create account at https://www.kaggle.com
2. Go to Account Settings
3. Scroll to API section
4. Click "Create New API Token"
5. Move downloaded `kaggle.json` to `~/.kaggle/`
6. On Linux/Mac: `chmod 600 ~/.kaggle/kaggle.json`

## Dataset Structure

After download, you should have:

```
data/
├── README.md (this file)
└── kaggle_hate_speech/
    └── labeled_data.csv (or similar)
```

## Verifying Dataset

To verify your dataset is loaded correctly:

```bash
python setup_dataset.py --verify-only
```

Or test loading in Python:

```python
from src.data_loader import DataLoader

loader = DataLoader()
df = loader.load_hate_speech_offensive_language_dataset()
loader.print_dataset_info(df)
```
