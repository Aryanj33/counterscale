# 🚀 Quick Start Guide

Get up and running with the Hate Speech Detection System in just a few minutes!

## Prerequisites

- Python 3.8 or higher
- pip
- Internet connection (for dataset download)

## Installation (5 minutes)

### 1. Clone and Setup

```bash
# Clone the repository
git clone <repository-url>
cd hate-speech-detection

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Download NLTK Data

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

### 3. Setup Dataset

```bash
python setup_dataset.py
```

**Note**: You'll need a Kaggle account and API token. Follow the on-screen instructions.

## Quick Demo (2 minutes)

### Option 1: Run the Web App (Easiest)

```bash
streamlit run app/streamlit_app.py
```

Open `http://localhost:8501` in your browser and try predicting some texts!

### Option 2: Train Your Own Model

```bash
python train.py
```

Wait 5-10 minutes for training to complete, then run the web app.

## Example Usage

### Predict Single Text

```python
from src.preprocessing import TextPreprocessor
from src.feature_engineering import FeatureExtractor
from src.models import HateSpeechClassifier

# Load components
preprocessor = TextPreprocessor()
feature_extractor = FeatureExtractor()
feature_extractor.load_vectorizers('models/')

classifier = HateSpeechClassifier()
classifier.load_model('models/best_model.pkl')

# Make prediction
text = "Your text here"
cleaned = preprocessor.preprocess_text(text)
features, _ = feature_extractor.extract_tfidf_features([cleaned], fit=False)
prediction = classifier.predict(features)[0]

labels = ['Hate Speech', 'Offensive Language', 'Neutral']
print(f"Prediction: {labels[prediction]}")
```

## Next Steps

1. ✅ **Explore the Web App**: Try different texts and see how the model performs
2. ✅ **Check the Notebook**: Open `notebooks/eda_and_model_comparison.ipynb`
3. ✅ **Read the Docs**: Check out `README.md` for detailed documentation
4. ✅ **Customize**: Modify `config.yaml` to tune hyperparameters

## Common Issues

### "Model not found"
→ Run `python train.py` first to train the model

### "Dataset not found"
→ Run `python setup_dataset.py` to download the dataset

### "Import errors"
→ Make sure you activated the virtual environment and installed dependencies

## Need Help?

- Check the full [README.md](README.md)
- Review the [data/README.md](data/README.md) for dataset issues
- Ensure all dependencies are installed: `pip list`

---

**Ready to go! 🎉**

Start with:
```bash
streamlit run app/streamlit_app.py
```
