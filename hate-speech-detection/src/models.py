"""
Machine Learning Models Module for Hate Speech Detection
JIIT Noida B.Tech Project

This module provides:
- Multiple ML models (Logistic Regression, Random Forest, SVM)
- Hyperparameter tuning using GridSearchCV
- Class imbalance handling
- Model training and prediction
- Model persistence
"""

import logging
from typing import Dict, Optional, Tuple, Any
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HateSpeechClassifier:
    """
    Wrapper class for hate speech classification models.
    """

    def __init__(
        self,
        model_type: str = 'logistic_regression',
        config: Optional[Dict] = None,
        handle_imbalance: bool = True
    ):
        """
        Initialize the classifier.

        Args:
            model_type: Type of model ('logistic_regression', 'random_forest', 'svm')
            config: Configuration dictionary for the model
            handle_imbalance: Whether to handle class imbalance using SMOTE
        """
        self.model_type = model_type
        self.config = config or self._default_config()
        self.handle_imbalance = handle_imbalance
        self.model = None
        self.class_names = ['Hate Speech', 'Offensive Language', 'Neutral']
        self.smote = None

        # Initialize model
        self._initialize_model()

    def _default_config(self) -> Dict:
        """Return default model configuration."""
        return {
            'logistic_regression': {
                'max_iter': 1000,
                'C': 1.0,
                'penalty': 'l2',
                'solver': 'lbfgs',
                'class_weight': 'balanced',
                'random_state': 42
            },
            'random_forest': {
                'n_estimators': 200,
                'max_depth': 20,
                'min_samples_split': 5,
                'min_samples_leaf': 2,
                'max_features': 'sqrt',
                'class_weight': 'balanced',
                'random_state': 42,
                'n_jobs': -1
            },
            'svm': {
                'C': 1.0,
                'kernel': 'linear',
                'class_weight': 'balanced',
                'max_iter': 1000,
                'random_state': 42
            }
        }

    def _initialize_model(self):
        """Initialize the model based on model_type."""
        model_config = self.config.get(self.model_type, {})

        if self.model_type == 'logistic_regression':
            self.model = LogisticRegression(**model_config)
            logger.info("Initialized Logistic Regression model")

        elif self.model_type == 'random_forest':
            self.model = RandomForestClassifier(**model_config)
            logger.info("Initialized Random Forest model")

        elif self.model_type == 'svm':
            self.model = SVC(**model_config, probability=True)
            logger.info("Initialized SVM model")

        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def handle_class_imbalance(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Handle class imbalance using SMOTE.

        Args:
            X: Feature matrix
            y: Target labels

        Returns:
            Tuple of (resampled features, resampled labels)
        """
        logger.info("Handling class imbalance with SMOTE...")

        # Check class distribution
        unique, counts = np.unique(y, return_counts=True)
        logger.info(f"Original class distribution: {dict(zip(unique, counts))}")

        # Apply SMOTE
        self.smote = SMOTE(random_state=42)
        X_resampled, y_resampled = self.smote.fit_resample(X, y)

        # Check new distribution
        unique, counts = np.unique(y_resampled, return_counts=True)
        logger.info(f"Resampled class distribution: {dict(zip(unique, counts))}")

        return X_resampled, y_resampled

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        use_cross_validation: bool = True,
        cv_folds: int = 5
    ) -> Dict[str, Any]:
        """
        Train the model.

        Args:
            X_train: Training features
            y_train: Training labels
            use_cross_validation: Whether to perform cross-validation
            cv_folds: Number of folds for cross-validation

        Returns:
            Dictionary containing training results
        """
        logger.info(f"Training {self.model_type} model...")
        logger.info(f"Training set size: {X_train.shape}")

        # Handle class imbalance if enabled
        if self.handle_imbalance:
            X_train, y_train = self.handle_class_imbalance(X_train, y_train)

        # Perform cross-validation before final training
        results = {}
        if use_cross_validation:
            logger.info(f"Performing {cv_folds}-fold cross-validation...")

            cv_scores = cross_val_score(
                self.model, X_train, y_train,
                cv=cv_folds,
                scoring='f1_weighted',
                n_jobs=-1
            )

            results['cv_scores'] = cv_scores
            results['cv_mean'] = cv_scores.mean()
            results['cv_std'] = cv_scores.std()

            logger.info(
                f"Cross-validation F1 Score: {results['cv_mean']:.4f} "
                f"(+/- {results['cv_std']:.4f})"
            )

        # Train final model on full training set
        logger.info("Training final model...")
        self.model.fit(X_train, y_train)

        logger.info("Training completed successfully")

        return results

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.

        Args:
            X: Feature matrix

        Returns:
            Predicted labels
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")

        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.

        Args:
            X: Feature matrix

        Returns:
            Class probabilities
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")

        return self.model.predict_proba(X)

    def get_feature_importance(self) -> Optional[np.ndarray]:
        """
        Get feature importance (for applicable models).

        Returns:
            Feature importance array or None
        """
        if self.model_type == 'logistic_regression':
            # For logistic regression, use absolute values of coefficients
            # For multi-class, average across classes
            coef = np.abs(self.model.coef_)
            if coef.shape[0] > 1:
                return np.mean(coef, axis=0)
            return coef[0]

        elif self.model_type == 'random_forest':
            return self.model.feature_importances_

        else:
            logger.warning(f"Feature importance not available for {self.model_type}")
            return None

    def save_model(self, filepath: str):
        """
        Save the trained model to disk.

        Args:
            filepath: Path to save the model
        """
        if self.model is None:
            raise ValueError("No model to save. Train the model first.")

        model_data = {
            'model': self.model,
            'model_type': self.model_type,
            'config': self.config,
            'class_names': self.class_names,
            'handle_imbalance': self.handle_imbalance
        }

        joblib.dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")

    def load_model(self, filepath: str):
        """
        Load a trained model from disk.

        Args:
            filepath: Path to the saved model
        """
        model_data = joblib.load(filepath)

        self.model = model_data['model']
        self.model_type = model_data['model_type']
        self.config = model_data['config']
        self.class_names = model_data.get('class_names', self.class_names)
        self.handle_imbalance = model_data.get('handle_imbalance', True)

        logger.info(f"Model loaded from {filepath}")


class ModelComparison:
    """
    Class to compare multiple models.
    """

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize ModelComparison.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.models = {}
        self.results = {}

    def train_all_models(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        model_types: Optional[list] = None
    ) -> Dict:
        """
        Train and evaluate all models.

        Args:
            X_train: Training features
            y_train: Training labels
            X_test: Test features
            y_test: Test labels
            model_types: List of model types to train

        Returns:
            Dictionary containing results for all models
        """
        if model_types is None:
            model_types = ['logistic_regression', 'random_forest', 'svm']

        for model_type in model_types:
            logger.info(f"\n{'=' * 80}")
            logger.info(f"Training {model_type.upper()}")
            logger.info(f"{'=' * 80}")

            # Initialize and train model
            classifier = HateSpeechClassifier(
                model_type=model_type,
                config=self.config
            )

            train_results = classifier.train(X_train, y_train)

            # Make predictions
            y_pred = classifier.predict(X_test)
            y_proba = classifier.predict_proba(X_test)

            # Store model and results
            self.models[model_type] = classifier
            self.results[model_type] = {
                'train_results': train_results,
                'predictions': y_pred,
                'probabilities': y_proba,
                'y_test': y_test
            }

        return self.results

    def get_best_model(self, metric: str = 'cv_mean') -> Tuple[str, HateSpeechClassifier]:
        """
        Get the best performing model based on a metric.

        Args:
            metric: Metric to use for comparison

        Returns:
            Tuple of (model_type, classifier)
        """
        best_score = -np.inf
        best_model_type = None

        for model_type, results in self.results.items():
            score = results['train_results'].get(metric, -np.inf)
            if score > best_score:
                best_score = score
                best_model_type = model_type

        logger.info(f"Best model: {best_model_type} (score: {best_score:.4f})")

        return best_model_type, self.models[best_model_type]

    def print_comparison(self):
        """Print comparison of all models."""
        print("\n" + "=" * 80)
        print("Model Comparison Results")
        print("=" * 80)

        for model_type, results in self.results.items():
            train_results = results['train_results']

            print(f"\n{model_type.upper()}:")
            if 'cv_mean' in train_results:
                print(
                    f"  Cross-validation F1: {train_results['cv_mean']:.4f} "
                    f"(+/- {train_results['cv_std']:.4f})"
                )

        print("\n" + "=" * 80)


class HyperparameterTuner:
    """
    Class for hyperparameter tuning using GridSearchCV.
    """

    def __init__(self, model_type: str, param_grid: Dict):
        """
        Initialize HyperparameterTuner.

        Args:
            model_type: Type of model to tune
            param_grid: Dictionary of parameters to search
        """
        self.model_type = model_type
        self.param_grid = param_grid
        self.best_estimator = None
        self.best_params = None
        self.best_score = None

    def tune(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        cv_folds: int = 3,
        scoring: str = 'f1_weighted'
    ) -> Dict:
        """
        Perform hyperparameter tuning.

        Args:
            X_train: Training features
            y_train: Training labels
            cv_folds: Number of cross-validation folds
            scoring: Scoring metric

        Returns:
            Dictionary containing tuning results
        """
        logger.info(f"Tuning hyperparameters for {self.model_type}...")

        # Initialize base model
        classifier = HateSpeechClassifier(model_type=self.model_type)

        # Perform grid search
        grid_search = GridSearchCV(
            classifier.model,
            self.param_grid,
            cv=cv_folds,
            scoring=scoring,
            n_jobs=-1,
            verbose=1
        )

        grid_search.fit(X_train, y_train)

        self.best_estimator = grid_search.best_estimator_
        self.best_params = grid_search.best_params_
        self.best_score = grid_search.best_score_

        logger.info(f"Best parameters: {self.best_params}")
        logger.info(f"Best score: {self.best_score:.4f}")

        return {
            'best_params': self.best_params,
            'best_score': self.best_score,
            'cv_results': grid_search.cv_results_
        }


def main():
    """
    Example usage of model classes.
    """
    # Generate sample data
    from sklearn.datasets import make_classification

    X, y = make_classification(
        n_samples=1000,
        n_features=100,
        n_informative=20,
        n_classes=3,
        random_state=42
    )

    # Split data
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("=" * 80)
    print("Model Training Example")
    print("=" * 80)

    # Train a single model
    classifier = HateSpeechClassifier(model_type='logistic_regression')
    results = classifier.train(X_train, y_train)

    # Make predictions
    y_pred = classifier.predict(X_test)

    print(f"\nPredictions shape: {y_pred.shape}")
    print(f"Sample predictions: {y_pred[:10]}")

    # Compare multiple models
    print("\n" + "=" * 80)
    print("Model Comparison Example")
    print("=" * 80)

    comparison = ModelComparison()
    comparison.train_all_models(
        X_train, y_train, X_test, y_test,
        model_types=['logistic_regression', 'random_forest']
    )
    comparison.print_comparison()


if __name__ == "__main__":
    main()
