"""
Text Preprocessing Module for Hate Speech Detection
JIIT Noida B.Tech Project

This module provides comprehensive text preprocessing capabilities including:
- Text normalization (lowercase, URL removal, etc.)
- Tokenization
- Stopword removal (English and Hindi)
- Lemmatization
- Multilingual support (English and Hindi)
- Emoji handling
"""

import re
import string
import logging
from typing import List, Optional, Dict
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from langdetect import detect, LangDetectException

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)

try:
    nltk.data.find('corpora/omw-1.4')
except LookupError:
    nltk.download('omw-1.4', quiet=True)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TextPreprocessor:
    """
    Comprehensive text preprocessing class for hate speech detection.
    Handles both English and Hindi text with various cleaning operations.
    """

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the TextPreprocessor with configuration.

        Args:
            config: Dictionary containing preprocessing configuration
        """
        self.config = config or self._default_config()

        # Initialize NLTK components
        self.lemmatizer = WordNetLemmatizer()

        # Load stopwords for English and Hindi
        self.english_stopwords = set(stopwords.words('english'))

        # Hindi stopwords (basic set)
        self.hindi_stopwords = set([
            'और', 'है', 'हैं', 'का', 'के', 'की', 'को', 'में', 'से', 'पर',
            'यह', 'वह', 'ये', 'वे', 'था', 'थी', 'थे', 'हो', 'होता', 'होती',
            'होते', 'न', 'नहीं', 'ना', 'कि', 'जो', 'जब', 'तब', 'तो', 'ही',
            'भी', 'या', 'हूं', 'हूँ', 'था', 'थी', 'थे', 'एक', 'दो', 'तीन'
        ])

        self.all_stopwords = self.english_stopwords.union(self.hindi_stopwords)

        # Emoji pattern
        self.emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"  # emoticons
            "\U0001F300-\U0001F5FF"  # symbols & pictographs
            "\U0001F680-\U0001F6FF"  # transport & map symbols
            "\U0001F1E0-\U0001F1FF"  # flags
            "\U00002702-\U000027B0"
            "\U000024C2-\U0001F251"
            "]+",
            flags=re.UNICODE
        )

    def _default_config(self) -> Dict:
        """Return default preprocessing configuration."""
        return {
            'lowercase': True,
            'remove_urls': True,
            'remove_mentions': True,
            'remove_hashtags': True,
            'remove_special_chars': True,
            'remove_numbers': False,
            'remove_stopwords': True,
            'lemmatize': True,
            'min_token_length': 2,
            'max_token_length': 50
        }

    def detect_language(self, text: str) -> str:
        """
        Detect the language of the text.

        Args:
            text: Input text

        Returns:
            Language code ('en', 'hi', 'unknown')
        """
        try:
            lang = detect(text)
            return lang if lang in ['en', 'hi'] else 'unknown'
        except LangDetectException:
            return 'unknown'

    def remove_urls(self, text: str) -> str:
        """
        Remove URLs from text.

        Args:
            text: Input text

        Returns:
            Text with URLs removed
        """
        url_pattern = re.compile(r'https?://\S+|www\.\S+')
        return url_pattern.sub('', text)

    def remove_mentions(self, text: str) -> str:
        """
        Remove @mentions from text.

        Args:
            text: Input text

        Returns:
            Text with mentions removed
        """
        mention_pattern = re.compile(r'@\w+')
        return mention_pattern.sub('', text)

    def remove_hashtags(self, text: str) -> str:
        """
        Remove hashtags from text (but keep the text after #).

        Args:
            text: Input text

        Returns:
            Text with hashtags processed
        """
        # Keep the text after hashtag but remove the # symbol
        return re.sub(r'#(\w+)', r'\1', text)

    def remove_emojis(self, text: str) -> str:
        """
        Remove emojis from text.

        Args:
            text: Input text

        Returns:
            Text with emojis removed
        """
        return self.emoji_pattern.sub(r'', text)

    def remove_special_chars(self, text: str) -> str:
        """
        Remove special characters but keep essential punctuation.

        Args:
            text: Input text

        Returns:
            Text with special characters removed
        """
        # Keep only alphanumeric characters, spaces, and basic punctuation
        # Also keep Hindi Unicode characters (U+0900 to U+097F)
        pattern = re.compile(r'[^a-zA-Z0-9\s\u0900-\u097F.,!?]')
        text = pattern.sub(' ', text)

        # Remove multiple spaces
        text = re.sub(r'\s+', ' ', text)

        return text.strip()

    def remove_numbers(self, text: str) -> str:
        """
        Remove numbers from text.

        Args:
            text: Input text

        Returns:
            Text with numbers removed
        """
        return re.sub(r'\d+', '', text)

    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words.

        Args:
            text: Input text

        Returns:
            List of tokens
        """
        try:
            tokens = word_tokenize(text)
        except Exception as e:
            logger.warning(f"Tokenization failed: {e}. Using simple split.")
            tokens = text.split()

        return tokens

    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords from token list.

        Args:
            tokens: List of tokens

        Returns:
            List of tokens without stopwords
        """
        return [token for token in tokens if token.lower() not in self.all_stopwords]

    def lemmatize_tokens(self, tokens: List[str]) -> List[str]:
        """
        Lemmatize tokens.

        Args:
            tokens: List of tokens

        Returns:
            List of lemmatized tokens
        """
        # Only lemmatize English words (lemmatization doesn't work well for Hindi)
        lemmatized = []
        for token in tokens:
            try:
                # Check if token is primarily English characters
                if re.match(r'^[a-zA-Z]+$', token):
                    lemmatized.append(self.lemmatizer.lemmatize(token.lower()))
                else:
                    lemmatized.append(token)
            except Exception as e:
                logger.warning(f"Lemmatization failed for token '{token}': {e}")
                lemmatized.append(token)

        return lemmatized

    def filter_tokens_by_length(self, tokens: List[str]) -> List[str]:
        """
        Filter tokens by minimum and maximum length.

        Args:
            tokens: List of tokens

        Returns:
            Filtered list of tokens
        """
        min_len = self.config.get('min_token_length', 2)
        max_len = self.config.get('max_token_length', 50)

        return [
            token for token in tokens
            if min_len <= len(token) <= max_len
        ]

    def preprocess_text(self, text: str) -> str:
        """
        Apply all preprocessing steps to a single text.

        Args:
            text: Input text

        Returns:
            Preprocessed text
        """
        if not isinstance(text, str):
            return ""

        # Handle missing or empty text
        if pd.isna(text) or text.strip() == "":
            return ""

        # Convert to lowercase
        if self.config.get('lowercase', True):
            text = text.lower()

        # Remove URLs
        if self.config.get('remove_urls', True):
            text = self.remove_urls(text)

        # Remove mentions
        if self.config.get('remove_mentions', True):
            text = self.remove_mentions(text)

        # Remove hashtags
        if self.config.get('remove_hashtags', True):
            text = self.remove_hashtags(text)

        # Remove emojis
        text = self.remove_emojis(text)

        # Remove special characters
        if self.config.get('remove_special_chars', True):
            text = self.remove_special_chars(text)

        # Remove numbers
        if self.config.get('remove_numbers', False):
            text = self.remove_numbers(text)

        # Tokenize
        tokens = self.tokenize(text)

        # Remove stopwords
        if self.config.get('remove_stopwords', True):
            tokens = self.remove_stopwords(tokens)

        # Lemmatize
        if self.config.get('lemmatize', True):
            tokens = self.lemmatize_tokens(tokens)

        # Filter by length
        tokens = self.filter_tokens_by_length(tokens)

        # Join tokens back into text
        processed_text = ' '.join(tokens)

        return processed_text

    def preprocess_dataframe(
        self,
        df: pd.DataFrame,
        text_column: str = 'text',
        new_column: str = 'cleaned_text',
        show_progress: bool = True
    ) -> pd.DataFrame:
        """
        Preprocess text in a DataFrame.

        Args:
            df: Input DataFrame
            text_column: Name of column containing text
            new_column: Name of new column for cleaned text
            show_progress: Whether to show progress bar

        Returns:
            DataFrame with new cleaned text column
        """
        logger.info(f"Preprocessing {len(df)} texts...")

        if show_progress:
            try:
                from tqdm import tqdm
                tqdm.pandas(desc="Preprocessing")
                df[new_column] = df[text_column].progress_apply(self.preprocess_text)
            except ImportError:
                df[new_column] = df[text_column].apply(self.preprocess_text)
        else:
            df[new_column] = df[text_column].apply(self.preprocess_text)

        # Remove empty texts after preprocessing
        initial_count = len(df)
        df = df[df[new_column].str.strip() != '']
        removed_count = initial_count - len(df)

        if removed_count > 0:
            logger.info(f"Removed {removed_count} empty texts after preprocessing")

        logger.info(f"Preprocessing completed. Final dataset size: {len(df)}")

        return df

    def get_statistics(self, df: pd.DataFrame, text_column: str = 'text') -> Dict:
        """
        Get statistics about the text data.

        Args:
            df: Input DataFrame
            text_column: Name of column containing text

        Returns:
            Dictionary containing statistics
        """
        stats = {
            'total_texts': len(df),
            'empty_texts': df[text_column].isna().sum(),
            'avg_length': df[text_column].str.len().mean(),
            'median_length': df[text_column].str.len().median(),
            'max_length': df[text_column].str.len().max(),
            'min_length': df[text_column].str.len().min(),
            'avg_word_count': df[text_column].str.split().str.len().mean()
        }

        # Language detection on sample
        sample_size = min(100, len(df))
        sample = df[text_column].sample(n=sample_size, random_state=42)
        languages = sample.apply(self.detect_language).value_counts()
        stats['language_distribution'] = languages.to_dict()

        return stats


def main():
    """
    Example usage of TextPreprocessor.
    """
    # Example configuration
    config = {
        'lowercase': True,
        'remove_urls': True,
        'remove_mentions': True,
        'remove_hashtags': True,
        'remove_special_chars': True,
        'remove_numbers': False,
        'remove_stopwords': True,
        'lemmatize': True,
        'min_token_length': 2,
        'max_token_length': 50
    }

    # Initialize preprocessor
    preprocessor = TextPreprocessor(config)

    # Example texts
    example_texts = [
        "This is a @user tweet with #hashtag and url https://example.com",
        "I hate when people use offensive language! 😠",
        "यह एक हिंदी वाक्य है।",
        "Mixed language text with हिंदी and English"
    ]

    print("=" * 80)
    print("Text Preprocessing Examples")
    print("=" * 80)

    for i, text in enumerate(example_texts, 1):
        processed = preprocessor.preprocess_text(text)
        print(f"\n{i}. Original: {text}")
        print(f"   Processed: {processed}")
        print(f"   Language: {preprocessor.detect_language(text)}")


if __name__ == "__main__":
    main()
