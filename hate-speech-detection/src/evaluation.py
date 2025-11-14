"""
Model Evaluation Module for Hate Speech Detection
JIIT Noida B.Tech Project

This module provides comprehensive evaluation capabilities:
- Accuracy, Precision, Recall, F1-score
- Confusion matrix visualization
- Classification report
- ROC curves and AUC scores
- Feature importance analysis
- Performance comparison across models
"""

import logging
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    roc_curve, auc, roc_auc_score
)
from sklearn.preprocessing import label_binarize
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style for plots
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 10


class ModelEvaluator:
    """
    Comprehensive model evaluation class.
    """

    def __init__(self, class_names: Optional[List[str]] = None):
        """
        Initialize ModelEvaluator.

        Args:
            class_names: List of class names
        """
        self.class_names = class_names or ['Hate Speech', 'Offensive Language', 'Neutral']
        self.metrics = {}

    def calculate_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None
    ) -> Dict:
        """
        Calculate all evaluation metrics.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities (optional)

        Returns:
            Dictionary containing all metrics
        """
        logger.info("Calculating evaluation metrics...")

        metrics = {}

        # Basic metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['f1_score'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)

        # Per-class metrics
        metrics['precision_per_class'] = precision_score(
            y_true, y_pred, average=None, zero_division=0
        )
        metrics['recall_per_class'] = recall_score(
            y_true, y_pred, average=None, zero_division=0
        )
        metrics['f1_per_class'] = f1_score(
            y_true, y_pred, average=None, zero_division=0
        )

        # Confusion matrix
        metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)

        # AUC score (if probabilities provided)
        if y_proba is not None:
            try:
                n_classes = len(np.unique(y_true))
                if n_classes == 2:
                    metrics['auc'] = roc_auc_score(y_true, y_proba[:, 1])
                else:
                    metrics['auc'] = roc_auc_score(
                        y_true, y_proba,
                        multi_class='ovr',
                        average='weighted'
                    )
            except Exception as e:
                logger.warning(f"Could not calculate AUC: {e}")
                metrics['auc'] = None

        self.metrics = metrics

        logger.info(f"Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"Precision: {metrics['precision']:.4f}")
        logger.info(f"Recall: {metrics['recall']:.4f}")
        logger.info(f"F1 Score: {metrics['f1_score']:.4f}")

        return metrics

    def print_classification_report(self, y_true: np.ndarray, y_pred: np.ndarray):
        """
        Print detailed classification report.

        Args:
            y_true: True labels
            y_pred: Predicted labels
        """
        print("\n" + "=" * 80)
        print("CLASSIFICATION REPORT")
        print("=" * 80)

        report = classification_report(
            y_true, y_pred,
            target_names=self.class_names,
            digits=4
        )
        print(report)

    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        save_path: Optional[str] = None,
        normalize: bool = False
    ):
        """
        Plot confusion matrix.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            save_path: Path to save the plot
            normalize: Whether to normalize the confusion matrix
        """
        cm = confusion_matrix(y_true, y_pred)

        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2f'
            title = 'Normalized Confusion Matrix'
        else:
            fmt = 'd'
            title = 'Confusion Matrix'

        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt=fmt,
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar_kws={'label': 'Count' if not normalize else 'Proportion'}
        )

        plt.title(title, fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {save_path}")

        plt.close()

    def plot_roc_curves(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        save_path: Optional[str] = None
    ):
        """
        Plot ROC curves for all classes.

        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            save_path: Path to save the plot
        """
        n_classes = y_proba.shape[1]

        # Binarize labels
        y_true_bin = label_binarize(y_true, classes=range(n_classes))

        # Compute ROC curve and AUC for each class
        fpr = dict()
        tpr = dict()
        roc_auc = dict()

        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_proba[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])

        # Plot
        plt.figure(figsize=(10, 8))

        colors = ['blue', 'red', 'green', 'orange', 'purple']
        for i in range(n_classes):
            plt.plot(
                fpr[i], tpr[i],
                color=colors[i % len(colors)],
                lw=2,
                label=f'{self.class_names[i]} (AUC = {roc_auc[i]:.2f})'
            )

        plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')

        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves - Multi-class Classification', fontsize=14, fontweight='bold')
        plt.legend(loc='lower right', fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"ROC curves saved to {save_path}")

        plt.close()

    def plot_feature_importance(
        self,
        feature_importance: np.ndarray,
        feature_names: np.ndarray,
        top_n: int = 20,
        save_path: Optional[str] = None
    ):
        """
        Plot top N most important features.

        Args:
            feature_importance: Array of feature importance scores
            feature_names: Array of feature names
            top_n: Number of top features to plot
            save_path: Path to save the plot
        """
        # Get top N features
        top_indices = np.argsort(feature_importance)[-top_n:][::-1]
        top_features = feature_names[top_indices]
        top_importance = feature_importance[top_indices]

        # Plot
        plt.figure(figsize=(12, 8))
        y_pos = np.arange(len(top_features))

        plt.barh(y_pos, top_importance, align='center', alpha=0.8, color='steelblue')
        plt.yticks(y_pos, top_features)
        plt.xlabel('Importance Score', fontsize=12)
        plt.title(f'Top {top_n} Most Important Features', fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Feature importance plot saved to {save_path}")

        plt.close()

    def plot_metrics_comparison(
        self,
        models_metrics: Dict[str, Dict],
        save_path: Optional[str] = None
    ):
        """
        Plot comparison of metrics across different models.

        Args:
            models_metrics: Dictionary of {model_name: metrics_dict}
            save_path: Path to save the plot
        """
        metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1_score']

        # Prepare data
        model_names = list(models_metrics.keys())
        metric_values = {metric: [] for metric in metrics_to_plot}

        for model_name in model_names:
            for metric in metrics_to_plot:
                metric_values[metric].append(
                    models_metrics[model_name].get(metric, 0)
                )

        # Plot
        x = np.arange(len(model_names))
        width = 0.2

        fig, ax = plt.subplots(figsize=(12, 6))

        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

        for i, metric in enumerate(metrics_to_plot):
            offset = width * (i - 1.5)
            ax.bar(
                x + offset,
                metric_values[metric],
                width,
                label=metric.replace('_', ' ').title(),
                color=colors[i],
                alpha=0.8
            )

        ax.set_xlabel('Model', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([name.replace('_', ' ').title() for name in model_names])
        ax.legend(loc='lower right', fontsize=10)
        ax.set_ylim(0, 1.1)
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Metrics comparison plot saved to {save_path}")

        plt.close()

    def plot_class_distribution(
        self,
        y: np.ndarray,
        title: str = 'Class Distribution',
        save_path: Optional[str] = None
    ):
        """
        Plot class distribution.

        Args:
            y: Labels
            title: Plot title
            save_path: Path to save the plot
        """
        unique, counts = np.unique(y, return_counts=True)

        plt.figure(figsize=(10, 6))
        bars = plt.bar(
            range(len(unique)),
            counts,
            color=['#ff6b6b', '#feca57', '#48dbfb'],
            alpha=0.8
        )

        plt.xlabel('Class', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xticks(range(len(unique)), [self.class_names[i] for i in unique])

        # Add count labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width() / 2.,
                height,
                f'{int(height)}',
                ha='center',
                va='bottom',
                fontsize=10
            )

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Class distribution plot saved to {save_path}")

        plt.close()

    def generate_evaluation_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        feature_importance: Optional[np.ndarray] = None,
        feature_names: Optional[np.ndarray] = None,
        model_name: str = 'Model',
        output_dir: str = 'results'
    ):
        """
        Generate comprehensive evaluation report with all plots.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities (optional)
            feature_importance: Feature importance scores (optional)
            feature_names: Feature names (optional)
            model_name: Name of the model
            output_dir: Directory to save plots
        """
        logger.info(f"Generating evaluation report for {model_name}...")

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Calculate metrics
        metrics = self.calculate_metrics(y_true, y_pred, y_proba)

        # Print classification report
        self.print_classification_report(y_true, y_pred)

        # Plot confusion matrix
        cm_path = os.path.join(output_dir, f'{model_name}_confusion_matrix.png')
        self.plot_confusion_matrix(y_true, y_pred, save_path=cm_path)

        # Plot normalized confusion matrix
        cm_norm_path = os.path.join(output_dir, f'{model_name}_confusion_matrix_normalized.png')
        self.plot_confusion_matrix(y_true, y_pred, save_path=cm_norm_path, normalize=True)

        # Plot ROC curves if probabilities provided
        if y_proba is not None:
            roc_path = os.path.join(output_dir, f'{model_name}_roc_curves.png')
            self.plot_roc_curves(y_true, y_proba, save_path=roc_path)

        # Plot feature importance if provided
        if feature_importance is not None and feature_names is not None:
            fi_path = os.path.join(output_dir, f'{model_name}_feature_importance.png')
            self.plot_feature_importance(
                feature_importance,
                feature_names,
                save_path=fi_path
            )

        # Save metrics to JSON
        import json
        metrics_path = os.path.join(output_dir, f'{model_name}_metrics.json')

        # Convert numpy types to Python types for JSON serialization
        metrics_json = {}
        for key, value in metrics.items():
            if isinstance(value, np.ndarray):
                metrics_json[key] = value.tolist()
            elif isinstance(value, (np.integer, np.floating)):
                metrics_json[key] = float(value)
            else:
                metrics_json[key] = value

        with open(metrics_path, 'w') as f:
            json.dump(metrics_json, f, indent=2)

        logger.info(f"Evaluation report generated in {output_dir}")

        return metrics


def main():
    """
    Example usage of ModelEvaluator.
    """
    # Generate sample data
    np.random.seed(42)
    n_samples = 300

    y_true = np.random.randint(0, 3, n_samples)
    y_pred = y_true.copy()

    # Add some errors
    error_indices = np.random.choice(n_samples, size=30, replace=False)
    y_pred[error_indices] = np.random.randint(0, 3, 30)

    # Generate sample probabilities
    y_proba = np.random.dirichlet(np.ones(3), size=n_samples)

    print("=" * 80)
    print("Model Evaluation Example")
    print("=" * 80)

    # Initialize evaluator
    evaluator = ModelEvaluator()

    # Calculate metrics
    metrics = evaluator.calculate_metrics(y_true, y_pred, y_proba)

    # Print classification report
    evaluator.print_classification_report(y_true, y_pred)

    # Generate plots
    evaluator.plot_confusion_matrix(y_true, y_pred, save_path='example_cm.png')
    evaluator.plot_roc_curves(y_true, y_proba, save_path='example_roc.png')

    print("\nExample plots saved!")


if __name__ == "__main__":
    main()
