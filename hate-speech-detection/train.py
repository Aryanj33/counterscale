"""
Main Training Pipeline for Hate Speech Detection System
JIIT Noida B.Tech Project

This script orchestrates the entire training pipeline:
1. Load and preprocess data
2. Extract features
3. Train multiple models
4. Evaluate and compare models
5. Save best model
"""

import os
import sys
import argparse
import logging
import yaml
import joblib
import pandas as pd
import numpy as np
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.data_loader import DataLoader
from src.preprocessing import TextPreprocessor
from src.feature_engineering import FeatureExtractor
from src.models import HateSpeechClassifier, ModelComparison
from src.evaluation import ModelEvaluator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


class TrainingPipeline:
    """
    Complete training pipeline for hate speech detection.
    """

    def __init__(self, config_path: str = 'config.yaml'):
        """
        Initialize training pipeline.

        Args:
            config_path: Path to configuration file
        """
        logger.info("=" * 80)
        logger.info("HATE SPEECH DETECTION SYSTEM - TRAINING PIPELINE")
        logger.info("JIIT Noida B.Tech Project")
        logger.info("=" * 80)

        # Load configuration
        self.config = self.load_config(config_path)

        # Initialize components
        self.data_loader = DataLoader(data_dir=self.config['paths']['data_dir'])
        self.preprocessor = TextPreprocessor(config=self.config['preprocessing'])
        self.feature_extractor = FeatureExtractor(config=self.config['feature_engineering'])
        self.evaluator = ModelEvaluator()

        # Create directories
        self.create_directories()

        # Data placeholders
        self.train_df = None
        self.test_df = None
        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None

    def load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file."""
        if not os.path.exists(config_path):
            logger.warning(f"Config file not found: {config_path}. Using defaults.")
            return {}

        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        logger.info("Configuration loaded successfully")
        return config

    def create_directories(self):
        """Create necessary directories."""
        directories = [
            self.config['paths']['models_dir'],
            self.config['paths']['logs_dir'],
            self.config['paths']['results_dir']
        ]

        for directory in directories:
            os.makedirs(directory, exist_ok=True)

        logger.info("Directories created/verified")

    def load_data(self, data_path: Optional[str] = None):
        """
        Load dataset.

        Args:
            data_path: Optional path to data file
        """
        logger.info("\n" + "=" * 80)
        logger.info("STEP 1: LOADING DATA")
        logger.info("=" * 80)

        if data_path and os.path.exists(data_path):
            self.df = self.data_loader.load_from_csv(data_path)
        else:
            # Try to load from Kaggle
            self.df = self.data_loader.load_hate_speech_offensive_language_dataset()

        if self.df is None or len(self.df) == 0:
            logger.error("Failed to load dataset!")
            logger.error("Please run: python setup_dataset.py")
            sys.exit(1)

        # Print dataset info
        self.data_loader.print_dataset_info(self.df)

    def preprocess_data(self):
        """Preprocess text data."""
        logger.info("\n" + "=" * 80)
        logger.info("STEP 2: PREPROCESSING DATA")
        logger.info("=" * 80)

        # Get statistics before preprocessing
        logger.info("Text statistics before preprocessing:")
        stats_before = self.preprocessor.get_statistics(self.df, 'text')
        logger.info(f"Average length: {stats_before['avg_length']:.2f} characters")

        # Preprocess
        self.df = self.preprocessor.preprocess_dataframe(
            self.df,
            text_column='text',
            new_column='cleaned_text',
            show_progress=True
        )

        # Get statistics after preprocessing
        logger.info("Text statistics after preprocessing:")
        stats_after = self.preprocessor.get_statistics(self.df, 'cleaned_text')
        logger.info(f"Average length: {stats_after['avg_length']:.2f} characters")

        logger.info("Preprocessing completed")

    def split_data(self):
        """Split data into train and test sets."""
        logger.info("\n" + "=" * 80)
        logger.info("STEP 3: SPLITTING DATA")
        logger.info("=" * 80)

        self.train_df, self.test_df = self.data_loader.split_dataset(
            self.df,
            train_size=self.config['data']['train_size'],
            random_state=self.config['data']['random_state'],
            stratify=True
        )

        logger.info("Data split completed")

    def extract_features(self):
        """Extract features from text."""
        logger.info("\n" + "=" * 80)
        logger.info("STEP 4: FEATURE EXTRACTION")
        logger.info("=" * 80)

        # Extract TF-IDF features
        logger.info("Extracting TF-IDF features...")
        self.X_train, _ = self.feature_extractor.extract_tfidf_features(
            self.train_df['cleaned_text'].tolist(),
            fit=True
        )

        self.X_test, _ = self.feature_extractor.extract_tfidf_features(
            self.test_df['cleaned_text'].tolist(),
            fit=False
        )

        # Get labels
        self.y_train = self.train_df['label'].values
        self.y_test = self.test_df['label'].values

        logger.info(f"Training features shape: {self.X_train.shape}")
        logger.info(f"Testing features shape: {self.X_test.shape}")

        # Save vectorizers
        self.feature_extractor.save_vectorizers(self.config['paths']['models_dir'])

    def train_models(self, model_types: Optional[list] = None):
        """
        Train and compare multiple models.

        Args:
            model_types: List of model types to train
        """
        logger.info("\n" + "=" * 80)
        logger.info("STEP 5: TRAINING MODELS")
        logger.info("=" * 80)

        if model_types is None:
            model_types = ['logistic_regression', 'random_forest']

        # Initialize model comparison
        self.model_comparison = ModelComparison(config=self.config['models'])

        # Train all models
        self.results = self.model_comparison.train_all_models(
            self.X_train, self.y_train,
            self.X_test, self.y_test,
            model_types=model_types
        )

        # Print comparison
        self.model_comparison.print_comparison()

        logger.info("Model training completed")

    def evaluate_models(self):
        """Evaluate all trained models."""
        logger.info("\n" + "=" * 80)
        logger.info("STEP 6: EVALUATING MODELS")
        logger.info("=" * 80)

        results_dir = self.config['paths']['results_dir']

        for model_type, result_data in self.results.items():
            logger.info(f"\nEvaluating {model_type}...")

            y_pred = result_data['predictions']
            y_proba = result_data['probabilities']

            # Get feature importance
            classifier = self.model_comparison.models[model_type]
            feature_importance = classifier.get_feature_importance()

            # Generate evaluation report
            self.evaluator.generate_evaluation_report(
                y_true=self.y_test,
                y_pred=y_pred,
                y_proba=y_proba,
                feature_importance=feature_importance,
                feature_names=self.feature_extractor.feature_names,
                model_name=model_type,
                output_dir=results_dir
            )

        logger.info("Model evaluation completed")

    def save_best_model(self):
        """Save the best performing model."""
        logger.info("\n" + "=" * 80)
        logger.info("STEP 7: SAVING BEST MODEL")
        logger.info("=" * 80)

        # Get best model
        best_model_type, best_classifier = self.model_comparison.get_best_model()

        # Save model
        model_path = os.path.join(
            self.config['paths']['models_dir'],
            'best_model.pkl'
        )
        best_classifier.save_model(model_path)

        # Save model metadata
        metadata = {
            'model_type': best_model_type,
            'trained_at': datetime.now().isoformat(),
            'train_samples': len(self.train_df),
            'test_samples': len(self.test_df),
            'feature_extractor': 'tfidf',
            'config': self.config
        }

        metadata_path = os.path.join(
            self.config['paths']['models_dir'],
            'model_metadata.pkl'
        )
        joblib.dump(metadata, metadata_path)

        logger.info(f"Best model ({best_model_type}) saved to {model_path}")

    def plot_comparison(self):
        """Plot comparison across all models."""
        logger.info("\n" + "=" * 80)
        logger.info("STEP 8: GENERATING COMPARISON PLOTS")
        logger.info("=" * 80)

        # Collect metrics from all models
        models_metrics = {}

        for model_type, result_data in self.results.items():
            y_pred = result_data['predictions']
            y_proba = result_data['probabilities']

            metrics = self.evaluator.calculate_metrics(
                self.y_test, y_pred, y_proba
            )

            models_metrics[model_type] = metrics

        # Plot comparison
        comparison_path = os.path.join(
            self.config['paths']['results_dir'],
            'models_comparison.png'
        )

        self.evaluator.plot_metrics_comparison(
            models_metrics,
            save_path=comparison_path
        )

        # Plot class distribution
        dist_path = os.path.join(
            self.config['paths']['results_dir'],
            'class_distribution.png'
        )

        self.evaluator.plot_class_distribution(
            self.y_train,
            title='Training Set Class Distribution',
            save_path=dist_path
        )

        logger.info("Comparison plots generated")

    def run(self, data_path: Optional[str] = None, model_types: Optional[list] = None):
        """
        Run complete training pipeline.

        Args:
            data_path: Optional path to data file
            model_types: List of model types to train
        """
        try:
            # Execute pipeline steps
            self.load_data(data_path)
            self.preprocess_data()
            self.split_data()
            self.extract_features()
            self.train_models(model_types)
            self.evaluate_models()
            self.save_best_model()
            self.plot_comparison()

            logger.info("\n" + "=" * 80)
            logger.info("✓ TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
            logger.info("=" * 80)

            logger.info("\nResults saved in:")
            logger.info(f"  Models: {self.config['paths']['models_dir']}")
            logger.info(f"  Evaluation: {self.config['paths']['results_dir']}")
            logger.info(f"  Logs: training.log")

            logger.info("\nNext steps:")
            logger.info("  1. Review evaluation metrics in results/")
            logger.info("  2. Run Streamlit app: streamlit run app/streamlit_app.py")
            logger.info("  3. Explore EDA notebook: jupyter notebook notebooks/eda.ipynb")

        except Exception as e:
            logger.error(f"\n✗ Training pipeline failed: {e}", exc_info=True)
            sys.exit(1)


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description='Train Hate Speech Detection Models'
    )
    parser.add_argument(
        '--data',
        type=str,
        default=None,
        help='Path to dataset CSV file'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--models',
        type=str,
        nargs='+',
        default=['logistic_regression', 'random_forest'],
        choices=['logistic_regression', 'random_forest', 'svm'],
        help='Models to train'
    )

    args = parser.parse_args()

    # Run pipeline
    pipeline = TrainingPipeline(config_path=args.config)
    pipeline.run(data_path=args.data, model_types=args.models)


if __name__ == "__main__":
    main()
