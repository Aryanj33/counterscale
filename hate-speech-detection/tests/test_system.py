"""
Unit Tests for Hate Speech Detection System
JIIT Noida B.Tech Project

Run tests with: pytest tests/test_system.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest
import pandas as pd
import numpy as np
from src.preprocessing import TextPreprocessor
from src.feature_engineering import FeatureExtractor
from src.models import HateSpeechClassifier
from src.data_loader import DataLoader


class TestPreprocessing:
    """Test text preprocessing functionality."""

    def setup_method(self):
        """Setup test fixtures."""
        self.preprocessor = TextPreprocessor()

    def test_remove_urls(self):
        """Test URL removal."""
        text = "Check this out https://example.com"
        result = self.preprocessor.remove_urls(text)
        assert "https://example.com" not in result

    def test_remove_mentions(self):
        """Test @mention removal."""
        text = "Hey @user how are you"
        result = self.preprocessor.remove_mentions(text)
        assert "@user" not in result

    def test_remove_hashtags(self):
        """Test hashtag removal."""
        text = "This is #awesome"
        result = self.preprocessor.remove_hashtags(text)
        assert "#" not in result

    def test_preprocess_text(self):
        """Test complete preprocessing pipeline."""
        text = "This is a TEST with @mention and https://url.com #hashtag"
        result = self.preprocessor.preprocess_text(text)

        assert isinstance(result, str)
        assert len(result) > 0
        assert "@mention" not in result
        assert "https" not in result

    def test_preprocess_empty_text(self):
        """Test preprocessing of empty text."""
        result = self.preprocessor.preprocess_text("")
        assert result == ""

    def test_preprocess_none(self):
        """Test preprocessing of None."""
        result = self.preprocessor.preprocess_text(None)
        assert result == ""


class TestFeatureEngineering:
    """Test feature extraction functionality."""

    def setup_method(self):
        """Setup test fixtures."""
        self.extractor = FeatureExtractor()
        self.sample_texts = [
            "i hate this",
            "this is offensive",
            "have a nice day"
        ]

    def test_tfidf_extraction(self):
        """Test TF-IDF feature extraction."""
        features, vectorizer = self.extractor.extract_tfidf_features(
            self.sample_texts,
            fit=True
        )

        assert features.shape[0] == len(self.sample_texts)
        assert features.shape[1] > 0
        assert vectorizer is not None

    def test_char_ngram_extraction(self):
        """Test character n-gram feature extraction."""
        features, vectorizer = self.extractor.extract_char_ngram_features(
            self.sample_texts,
            fit=True
        )

        assert features.shape[0] == len(self.sample_texts)
        assert features.shape[1] > 0

    def test_word2vec_training(self):
        """Test Word2Vec training."""
        model = self.extractor.train_word2vec(self.sample_texts)

        assert model is not None
        assert hasattr(model, 'wv')

    def test_word2vec_features(self):
        """Test Word2Vec feature extraction."""
        self.extractor.train_word2vec(self.sample_texts)
        features = self.extractor.extract_word2vec_features(self.sample_texts)

        assert features.shape[0] == len(self.sample_texts)
        assert features.shape[1] > 0


class TestModels:
    """Test model functionality."""

    def setup_method(self):
        """Setup test fixtures."""
        # Generate sample data
        self.X_train = np.random.rand(100, 50)
        self.y_train = np.random.randint(0, 3, 100)
        self.X_test = np.random.rand(20, 50)
        self.y_test = np.random.randint(0, 3, 20)

    def test_logistic_regression_training(self):
        """Test Logistic Regression training."""
        classifier = HateSpeechClassifier(model_type='logistic_regression')
        results = classifier.train(self.X_train, self.y_train, use_cross_validation=False)

        assert classifier.model is not None
        assert isinstance(results, dict)

    def test_random_forest_training(self):
        """Test Random Forest training."""
        classifier = HateSpeechClassifier(model_type='random_forest')
        results = classifier.train(self.X_train, self.y_train, use_cross_validation=False)

        assert classifier.model is not None
        assert isinstance(results, dict)

    def test_prediction(self):
        """Test model prediction."""
        classifier = HateSpeechClassifier(model_type='logistic_regression')
        classifier.train(self.X_train, self.y_train, use_cross_validation=False)

        predictions = classifier.predict(self.X_test)

        assert len(predictions) == len(self.X_test)
        assert all(0 <= p <= 2 for p in predictions)

    def test_predict_proba(self):
        """Test probability prediction."""
        classifier = HateSpeechClassifier(model_type='logistic_regression')
        classifier.train(self.X_train, self.y_train, use_cross_validation=False)

        probabilities = classifier.predict_proba(self.X_test)

        assert probabilities.shape == (len(self.X_test), 3)
        assert all(abs(row.sum() - 1.0) < 0.01 for row in probabilities)


class TestDataLoader:
    """Test data loading functionality."""

    def setup_method(self):
        """Setup test fixtures."""
        self.loader = DataLoader(data_dir='test_data')

    def test_create_sample_dataset(self):
        """Test sample dataset creation."""
        df = self.loader.create_sample_dataset(n_samples=30)

        assert len(df) > 0
        assert 'text' in df.columns
        assert 'label' in df.columns
        assert all(label in [0, 1, 2] for label in df['label'])

    def test_split_dataset(self):
        """Test dataset splitting."""
        df = self.loader.create_sample_dataset(n_samples=100)
        train_df, test_df = self.loader.split_dataset(df, train_size=0.8)

        assert len(train_df) + len(test_df) == len(df)
        assert len(train_df) > len(test_df)

    def test_get_dataset_statistics(self):
        """Test dataset statistics calculation."""
        df = self.loader.create_sample_dataset(n_samples=100)
        stats = self.loader.get_dataset_statistics(df)

        assert 'total_samples' in stats
        assert 'class_distribution' in stats
        assert stats['total_samples'] == len(df)


class TestIntegration:
    """Integration tests for the complete pipeline."""

    def test_end_to_end_pipeline(self):
        """Test complete pipeline from text to prediction."""
        # Initialize components
        loader = DataLoader()
        preprocessor = TextPreprocessor()
        feature_extractor = FeatureExtractor()

        # Create sample data
        df = loader.create_sample_dataset(n_samples=50)

        # Preprocess
        df = preprocessor.preprocess_dataframe(df, 'text', 'cleaned_text', show_progress=False)

        # Split
        train_df, test_df = loader.split_dataset(df, train_size=0.8)

        # Extract features
        X_train, _ = feature_extractor.extract_tfidf_features(
            train_df['cleaned_text'].tolist(),
            fit=True
        )
        X_test, _ = feature_extractor.extract_tfidf_features(
            test_df['cleaned_text'].tolist(),
            fit=False
        )

        y_train = train_df['label'].values
        y_test = test_df['label'].values

        # Train model
        classifier = HateSpeechClassifier(model_type='logistic_regression')
        classifier.train(X_train, y_train, use_cross_validation=False)

        # Predict
        predictions = classifier.predict(X_test)

        # Verify
        assert len(predictions) == len(y_test)
        assert all(0 <= p <= 2 for p in predictions)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
