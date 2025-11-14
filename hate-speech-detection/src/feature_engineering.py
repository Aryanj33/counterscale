"""
Feature Engineering Module for Hate Speech Detection
JIIT Noida B.Tech Project

This module provides multiple feature extraction techniques:
- TF-IDF vectorization (unigrams, bigrams, trigrams)
- Character and word-level n-grams
- Word embeddings (Word2Vec, average embeddings)
"""

import logging
from typing import List, Tuple, Optional, Dict
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from gensim.models import Word2Vec
from gensim.utils import simple_preprocess
import joblib

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureExtractor:
    """
    Feature extraction class supporting multiple techniques for text vectorization.
    """

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the FeatureExtractor with configuration.

        Args:
            config: Dictionary containing feature extraction configuration
        """
        self.config = config or self._default_config()
        self.tfidf_vectorizer = None
        self.char_vectorizer = None
        self.word2vec_model = None
        self.feature_names = None

    def _default_config(self) -> Dict:
        """Return default feature extraction configuration."""
        return {
            'tfidf': {
                'max_features': 5000,
                'ngram_range': (1, 2),
                'min_df': 2,
                'max_df': 0.95,
                'sublinear_tf': True
            },
            'char_ngrams': {
                'ngram_range': (2, 4),
                'max_features': 3000
            },
            'word2vec': {
                'vector_size': 100,
                'window': 5,
                'min_count': 2,
                'workers': 4,
                'epochs': 10
            }
        }

    def extract_tfidf_features(
        self,
        texts: List[str],
        fit: bool = True
    ) -> Tuple[np.ndarray, TfidfVectorizer]:
        """
        Extract TF-IDF features from text.

        Args:
            texts: List of text documents
            fit: Whether to fit the vectorizer (True for training, False for testing)

        Returns:
            Tuple of (feature matrix, vectorizer)
        """
        config = self.config['tfidf']

        if fit or self.tfidf_vectorizer is None:
            logger.info("Fitting TF-IDF vectorizer...")
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=config['max_features'],
                ngram_range=tuple(config['ngram_range']),
                min_df=config['min_df'],
                max_df=config['max_df'],
                sublinear_tf=config['sublinear_tf'],
                strip_accents='unicode',
                analyzer='word',
                token_pattern=r'\w{1,}',
                stop_words=None  # Already removed in preprocessing
            )
            features = self.tfidf_vectorizer.fit_transform(texts)
            self.feature_names = self.tfidf_vectorizer.get_feature_names_out()
            logger.info(f"TF-IDF features shape: {features.shape}")
        else:
            logger.info("Transforming with existing TF-IDF vectorizer...")
            features = self.tfidf_vectorizer.transform(texts)

        return features.toarray(), self.tfidf_vectorizer

    def extract_char_ngram_features(
        self,
        texts: List[str],
        fit: bool = True
    ) -> Tuple[np.ndarray, TfidfVectorizer]:
        """
        Extract character n-gram features from text.

        Args:
            texts: List of text documents
            fit: Whether to fit the vectorizer

        Returns:
            Tuple of (feature matrix, vectorizer)
        """
        config = self.config['char_ngrams']

        if fit or self.char_vectorizer is None:
            logger.info("Fitting character n-gram vectorizer...")
            self.char_vectorizer = TfidfVectorizer(
                max_features=config['max_features'],
                ngram_range=tuple(config['ngram_range']),
                analyzer='char',
                strip_accents='unicode'
            )
            features = self.char_vectorizer.fit_transform(texts)
            logger.info(f"Character n-gram features shape: {features.shape}")
        else:
            logger.info("Transforming with existing character n-gram vectorizer...")
            features = self.char_vectorizer.transform(texts)

        return features.toarray(), self.char_vectorizer

    def train_word2vec(
        self,
        texts: List[str],
        save_path: Optional[str] = None
    ) -> Word2Vec:
        """
        Train Word2Vec model on the corpus.

        Args:
            texts: List of text documents
            save_path: Optional path to save the model

        Returns:
            Trained Word2Vec model
        """
        config = self.config['word2vec']

        logger.info("Training Word2Vec model...")

        # Tokenize texts for Word2Vec
        sentences = [simple_preprocess(text) for text in texts]

        # Train Word2Vec model
        self.word2vec_model = Word2Vec(
            sentences=sentences,
            vector_size=config['vector_size'],
            window=config['window'],
            min_count=config['min_count'],
            workers=config['workers'],
            epochs=config['epochs'],
            sg=0,  # CBOW
            seed=42
        )

        logger.info(f"Word2Vec vocabulary size: {len(self.word2vec_model.wv)}")

        # Save model if path provided
        if save_path:
            self.word2vec_model.save(save_path)
            logger.info(f"Word2Vec model saved to {save_path}")

        return self.word2vec_model

    def text_to_word2vec_vector(self, text: str) -> np.ndarray:
        """
        Convert text to Word2Vec vector by averaging word vectors.

        Args:
            text: Input text

        Returns:
            Average Word2Vec vector
        """
        if self.word2vec_model is None:
            raise ValueError("Word2Vec model not trained. Call train_word2vec first.")

        tokens = simple_preprocess(text)
        vector_size = self.word2vec_model.vector_size

        # Get vectors for words in vocabulary
        word_vectors = []
        for token in tokens:
            if token in self.word2vec_model.wv:
                word_vectors.append(self.word2vec_model.wv[token])

        # Average the vectors
        if len(word_vectors) > 0:
            return np.mean(word_vectors, axis=0)
        else:
            # Return zero vector if no words in vocabulary
            return np.zeros(vector_size)

    def extract_word2vec_features(
        self,
        texts: List[str]
    ) -> np.ndarray:
        """
        Extract Word2Vec features for all texts.

        Args:
            texts: List of text documents

        Returns:
            Feature matrix with averaged Word2Vec vectors
        """
        if self.word2vec_model is None:
            raise ValueError("Word2Vec model not trained. Call train_word2vec first.")

        logger.info("Extracting Word2Vec features...")

        features = np.array([
            self.text_to_word2vec_vector(text)
            for text in texts
        ])

        logger.info(f"Word2Vec features shape: {features.shape}")

        return features

    def get_top_features(
        self,
        feature_importance: np.ndarray,
        top_n: int = 20
    ) -> List[Tuple[str, float]]:
        """
        Get top N features by importance.

        Args:
            feature_importance: Array of feature importance scores
            top_n: Number of top features to return

        Returns:
            List of (feature_name, importance) tuples
        """
        if self.feature_names is None:
            logger.warning("Feature names not available")
            return []

        # Get indices of top features
        top_indices = np.argsort(feature_importance)[-top_n:][::-1]

        # Get feature names and importance scores
        top_features = [
            (self.feature_names[idx], feature_importance[idx])
            for idx in top_indices
        ]

        return top_features

    def save_vectorizers(self, output_dir: str):
        """
        Save trained vectorizers to disk.

        Args:
            output_dir: Directory to save vectorizers
        """
        import os
        os.makedirs(output_dir, exist_ok=True)

        if self.tfidf_vectorizer is not None:
            tfidf_path = os.path.join(output_dir, 'tfidf_vectorizer.pkl')
            joblib.dump(self.tfidf_vectorizer, tfidf_path)
            logger.info(f"TF-IDF vectorizer saved to {tfidf_path}")

        if self.char_vectorizer is not None:
            char_path = os.path.join(output_dir, 'char_vectorizer.pkl')
            joblib.dump(self.char_vectorizer, char_path)
            logger.info(f"Character n-gram vectorizer saved to {char_path}")

        if self.word2vec_model is not None:
            w2v_path = os.path.join(output_dir, 'word2vec_model.w2v')
            self.word2vec_model.save(w2v_path)
            logger.info(f"Word2Vec model saved to {w2v_path}")

    def load_vectorizers(self, input_dir: str):
        """
        Load trained vectorizers from disk.

        Args:
            input_dir: Directory containing saved vectorizers
        """
        import os

        tfidf_path = os.path.join(input_dir, 'tfidf_vectorizer.pkl')
        if os.path.exists(tfidf_path):
            self.tfidf_vectorizer = joblib.load(tfidf_path)
            self.feature_names = self.tfidf_vectorizer.get_feature_names_out()
            logger.info(f"TF-IDF vectorizer loaded from {tfidf_path}")

        char_path = os.path.join(input_dir, 'char_vectorizer.pkl')
        if os.path.exists(char_path):
            self.char_vectorizer = joblib.load(char_path)
            logger.info(f"Character n-gram vectorizer loaded from {char_path}")

        w2v_path = os.path.join(input_dir, 'word2vec_model.w2v')
        if os.path.exists(w2v_path):
            self.word2vec_model = Word2Vec.load(w2v_path)
            logger.info(f"Word2Vec model loaded from {w2v_path}")


class FeatureComparison:
    """
    Class to compare different feature extraction methods.
    """

    def __init__(self):
        """Initialize FeatureComparison."""
        self.results = {}

    def compare_features(
        self,
        texts: List[str],
        labels: np.ndarray,
        feature_extractor: FeatureExtractor
    ) -> Dict:
        """
        Compare different feature extraction methods.

        Args:
            texts: List of text documents
            labels: Target labels
            feature_extractor: FeatureExtractor instance

        Returns:
            Dictionary containing comparison results
        """
        from sklearn.model_selection import cross_val_score
        from sklearn.linear_model import LogisticRegression

        results = {}

        # Compare TF-IDF features
        logger.info("Evaluating TF-IDF features...")
        tfidf_features, _ = feature_extractor.extract_tfidf_features(texts)

        lr = LogisticRegression(max_iter=1000, random_state=42)
        tfidf_scores = cross_val_score(
            lr, tfidf_features, labels,
            cv=5, scoring='f1_weighted', n_jobs=-1
        )

        results['tfidf'] = {
            'mean_score': tfidf_scores.mean(),
            'std_score': tfidf_scores.std(),
            'feature_count': tfidf_features.shape[1]
        }

        # Compare character n-grams
        logger.info("Evaluating character n-gram features...")
        char_features, _ = feature_extractor.extract_char_ngram_features(texts)

        char_scores = cross_val_score(
            lr, char_features, labels,
            cv=5, scoring='f1_weighted', n_jobs=-1
        )

        results['char_ngrams'] = {
            'mean_score': char_scores.mean(),
            'std_score': char_scores.std(),
            'feature_count': char_features.shape[1]
        }

        # Compare Word2Vec features
        logger.info("Evaluating Word2Vec features...")
        feature_extractor.train_word2vec(texts)
        w2v_features = feature_extractor.extract_word2vec_features(texts)

        w2v_scores = cross_val_score(
            lr, w2v_features, labels,
            cv=5, scoring='f1_weighted', n_jobs=-1
        )

        results['word2vec'] = {
            'mean_score': w2v_scores.mean(),
            'std_score': w2v_scores.std(),
            'feature_count': w2v_features.shape[1]
        }

        self.results = results
        return results

    def print_comparison(self):
        """Print comparison results."""
        if not self.results:
            logger.warning("No results to display. Run compare_features first.")
            return

        print("\n" + "=" * 80)
        print("Feature Extraction Method Comparison")
        print("=" * 80)

        for method, metrics in self.results.items():
            print(f"\n{method.upper()}:")
            print(f"  Mean F1 Score: {metrics['mean_score']:.4f} (+/- {metrics['std_score']:.4f})")
            print(f"  Feature Count: {metrics['feature_count']}")

        print("\n" + "=" * 80)


def main():
    """
    Example usage of FeatureExtractor.
    """
    # Example texts
    example_texts = [
        "i hate this stupid product",
        "this is offensive content",
        "have a nice day everyone",
        "you are so dumb and annoying",
        "great work keep it up"
    ]

    # Example labels
    example_labels = np.array([0, 1, 2, 0, 2])  # 0: hate, 1: offensive, 2: neutral

    # Initialize feature extractor
    feature_extractor = FeatureExtractor()

    print("=" * 80)
    print("Feature Extraction Examples")
    print("=" * 80)

    # Extract TF-IDF features
    print("\n1. TF-IDF Features")
    tfidf_features, _ = feature_extractor.extract_tfidf_features(example_texts)
    print(f"   Shape: {tfidf_features.shape}")
    print(f"   Sample (first text, first 10 features): {tfidf_features[0][:10]}")

    # Extract character n-gram features
    print("\n2. Character N-gram Features")
    char_features, _ = feature_extractor.extract_char_ngram_features(example_texts)
    print(f"   Shape: {char_features.shape}")

    # Train Word2Vec and extract features
    print("\n3. Word2Vec Features")
    feature_extractor.train_word2vec(example_texts)
    w2v_features = feature_extractor.extract_word2vec_features(example_texts)
    print(f"   Shape: {w2v_features.shape}")
    print(f"   Sample (first text, first 10 dimensions): {w2v_features[0][:10]}")


if __name__ == "__main__":
    main()
