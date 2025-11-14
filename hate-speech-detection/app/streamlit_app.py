"""
Streamlit Web Application for Hate Speech Detection
JIIT Noida B.Tech Project

Features:
- Real-time text classification
- Confidence scores and visualizations
- Batch processing (CSV upload)
- Model performance metrics
- Feature importance analysis
- Interactive dashboard
"""

import os
import sys
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image
import io

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.preprocessing import TextPreprocessor
from src.feature_engineering import FeatureExtractor
from src.models import HateSpeechClassifier
from src.evaluation import ModelEvaluator

# Page configuration
st.set_page_config(
    page_title="Hate Speech Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for JIIT branding
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1e3a8a;
        font-weight: bold;
        text-align: center;
        padding: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #3b82f6;
        text-align: center;
        padding-bottom: 2rem;
    }
    .prediction-box {
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
        font-size: 1.2rem;
        font-weight: bold;
        text-align: center;
    }
    .hate-speech {
        background-color: #fee2e2;
        color: #991b1b;
        border: 2px solid #dc2626;
    }
    .offensive {
        background-color: #fed7aa;
        color: #9a3412;
        border: 2px solid #ea580c;
    }
    .neutral {
        background-color: #d1fae5;
        color: #065f46;
        border: 2px solid #10b981;
    }
    .metric-card {
        background-color: #f8fafc;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #e2e8f0;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Load the trained model and components."""
    try:
        # Load model
        model_path = '../models/best_model.pkl'
        if not os.path.exists(model_path):
            st.error("Model not found! Please train the model first using: python train.py")
            return None, None, None

        classifier = HateSpeechClassifier(model_type='logistic_regression')
        classifier.load_model(model_path)

        # Load preprocessor
        preprocessor = TextPreprocessor()

        # Load feature extractor
        feature_extractor = FeatureExtractor()
        feature_extractor.load_vectorizers('../models')

        return classifier, preprocessor, feature_extractor

    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None


def predict_text(text, classifier, preprocessor, feature_extractor):
    """
    Predict hate speech category for a single text.

    Args:
        text: Input text
        classifier: Trained classifier
        preprocessor: Text preprocessor
        feature_extractor: Feature extractor

    Returns:
        Tuple of (label, probabilities)
    """
    # Preprocess text
    cleaned_text = preprocessor.preprocess_text(text)

    if not cleaned_text.strip():
        return None, None

    # Extract features
    features, _ = feature_extractor.extract_tfidf_features(
        [cleaned_text],
        fit=False
    )

    # Predict
    label = classifier.predict(features)[0]
    probabilities = classifier.predict_proba(features)[0]

    return label, probabilities


def get_label_info(label):
    """Get label name and style class."""
    labels = {
        0: ("Hate Speech", "hate-speech", "🚨"),
        1: ("Offensive Language", "offensive", "⚠️"),
        2: ("Neutral", "neutral", "✅")
    }
    return labels.get(label, ("Unknown", "", "❓"))


def main():
    """Main application."""
    # Header
    st.markdown('<div class="main-header">🛡️ Hate Speech Detection System</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">JIIT Noida B.Tech Project</div>', unsafe_allow_html=True)

    # Load model
    classifier, preprocessor, feature_extractor = load_model()

    if classifier is None:
        st.stop()

    # Sidebar
    st.sidebar.title("⚙️ Options")

    app_mode = st.sidebar.selectbox(
        "Select Mode",
        ["Single Text Prediction", "Batch Processing", "Model Performance", "About"]
    )

    if app_mode == "Single Text Prediction":
        single_text_prediction(classifier, preprocessor, feature_extractor)

    elif app_mode == "Batch Processing":
        batch_processing(classifier, preprocessor, feature_extractor)

    elif app_mode == "Model Performance":
        model_performance()

    elif app_mode == "About":
        about_page()


def single_text_prediction(classifier, preprocessor, feature_extractor):
    """Single text prediction interface."""
    st.header("📝 Single Text Prediction")

    st.write("""
    Enter text to classify whether it contains hate speech, offensive language, or is neutral.
    The system will analyze the text and provide confidence scores for each category.
    """)

    # Text input
    user_input = st.text_area(
        "Enter text to analyze:",
        height=150,
        placeholder="Type or paste text here..."
    )

    # Confidence threshold
    confidence_threshold = st.slider(
        "Confidence Threshold:",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05,
        help="Minimum confidence score to display prediction"
    )

    if st.button("🔍 Analyze Text", type="primary"):
        if not user_input.strip():
            st.warning("Please enter some text to analyze.")
            return

        with st.spinner("Analyzing..."):
            # Predict
            label, probabilities = predict_text(
                user_input,
                classifier,
                preprocessor,
                feature_extractor
            )

            if label is None:
                st.warning("Could not analyze text. Please try different text.")
                return

            # Get label info
            label_name, style_class, emoji = get_label_info(label)
            confidence = probabilities[label]

            # Display results
            st.markdown("---")
            st.subheader("📊 Analysis Results")

            # Main prediction
            prediction_html = f'''
                <div class="prediction-box {style_class}">
                    {emoji} Prediction: {label_name}<br>
                    Confidence: {confidence:.2%}
                </div>
            '''
            st.markdown(prediction_html, unsafe_allow_html=True)

            # Check confidence threshold
            if confidence < confidence_threshold:
                st.info(f"⚠️ Confidence is below threshold ({confidence_threshold:.0%}). Results may be uncertain.")

            # Probability breakdown
            col1, col2 = st.columns([2, 1])

            with col1:
                st.subheader("Probability Breakdown")

                # Create bar chart
                labels = ['Hate Speech', 'Offensive Language', 'Neutral']
                colors = ['#dc2626', '#ea580c', '#10b981']

                fig = go.Figure(data=[
                    go.Bar(
                        x=labels,
                        y=probabilities * 100,
                        marker_color=colors,
                        text=[f'{p:.1f}%' for p in probabilities * 100],
                        textposition='auto',
                    )
                ])

                fig.update_layout(
                    yaxis_title="Probability (%)",
                    xaxis_title="Category",
                    height=400,
                    showlegend=False
                )

                st.plotly_chart(fig, use_container_width=True)

            with col2:
                st.subheader("Confidence Scores")

                for i, (lbl, prob) in enumerate(zip(labels, probabilities)):
                    st.metric(
                        label=lbl,
                        value=f"{prob:.2%}",
                        delta=None
                    )

            # Show preprocessed text
            with st.expander("🔎 View Preprocessed Text"):
                cleaned = preprocessor.preprocess_text(user_input)
                st.code(cleaned, language=None)

            # Example interpretations
            with st.expander("ℹ️ Understanding the Results"):
                st.write("""
                **Category Definitions:**

                - **🚨 Hate Speech**: Content that attacks or demeans individuals or groups based on attributes
                  such as race, ethnicity, gender, religion, or other characteristics.

                - **⚠️ Offensive Language**: Content that contains profanity, insults, or aggressive language
                  but does not target specific groups.

                - **✅ Neutral**: Content that is neither hateful nor offensive.

                **Confidence Score**: Indicates how certain the model is about its prediction.
                Higher scores indicate more confidence.
                """)


def batch_processing(classifier, preprocessor, feature_extractor):
    """Batch processing interface for CSV files."""
    st.header("📁 Batch Processing")

    st.write("""
    Upload a CSV file containing texts to analyze multiple entries at once.
    The file should have a column named 'text' containing the texts to analyze.
    """)

    # File upload
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=['csv'],
        help="CSV file with a 'text' column"
    )

    if uploaded_file is not None:
        try:
            # Load CSV
            df = pd.read_csv(uploaded_file)

            st.success(f"✓ Loaded {len(df)} rows")

            # Show first few rows
            with st.expander("Preview Data"):
                st.dataframe(df.head(10))

            # Check for text column
            text_column = st.selectbox(
                "Select text column:",
                options=df.columns.tolist(),
                index=0 if 'text' in df.columns else 0
            )

            if st.button("🚀 Analyze All Texts", type="primary"):
                with st.spinner(f"Analyzing {len(df)} texts..."):
                    # Process all texts
                    predictions = []
                    confidences = []

                    progress_bar = st.progress(0)

                    for idx, text in enumerate(df[text_column]):
                        if pd.notna(text):
                            label, probs = predict_text(
                                str(text),
                                classifier,
                                preprocessor,
                                feature_extractor
                            )

                            if label is not None:
                                predictions.append(label)
                                confidences.append(probs[label])
                            else:
                                predictions.append(-1)
                                confidences.append(0.0)
                        else:
                            predictions.append(-1)
                            confidences.append(0.0)

                        progress_bar.progress((idx + 1) / len(df))

                    # Add results to dataframe
                    df['prediction'] = predictions
                    df['confidence'] = confidences
                    df['category'] = df['prediction'].apply(
                        lambda x: ['Hate Speech', 'Offensive Language', 'Neutral'][x] if x >= 0 else 'Error'
                    )

                    progress_bar.empty()

                    # Display results
                    st.success("✓ Analysis completed!")

                    # Summary statistics
                    st.subheader("📊 Summary Statistics")

                    col1, col2, col3, col4 = st.columns(4)

                    valid_predictions = df[df['prediction'] >= 0]

                    with col1:
                        st.metric(
                            "Total Analyzed",
                            len(valid_predictions)
                        )

                    with col2:
                        hate_count = (valid_predictions['prediction'] == 0).sum()
                        st.metric(
                            "Hate Speech",
                            hate_count,
                            delta=f"{hate_count/len(valid_predictions)*100:.1f}%"
                        )

                    with col3:
                        offensive_count = (valid_predictions['prediction'] == 1).sum()
                        st.metric(
                            "Offensive",
                            offensive_count,
                            delta=f"{offensive_count/len(valid_predictions)*100:.1f}%"
                        )

                    with col4:
                        neutral_count = (valid_predictions['prediction'] == 2).sum()
                        st.metric(
                            "Neutral",
                            neutral_count,
                            delta=f"{neutral_count/len(valid_predictions)*100:.1f}%"
                        )

                    # Distribution chart
                    st.subheader("Category Distribution")

                    fig = px.pie(
                        valid_predictions,
                        names='category',
                        title='Distribution of Predictions',
                        color='category',
                        color_discrete_map={
                            'Hate Speech': '#dc2626',
                            'Offensive Language': '#ea580c',
                            'Neutral': '#10b981'
                        }
                    )

                    st.plotly_chart(fig, use_container_width=True)

                    # Show results table
                    st.subheader("Detailed Results")

                    # Filter options
                    filter_category = st.multiselect(
                        "Filter by category:",
                        options=['Hate Speech', 'Offensive Language', 'Neutral'],
                        default=['Hate Speech', 'Offensive Language', 'Neutral']
                    )

                    filtered_df = df[df['category'].isin(filter_category)]

                    st.dataframe(
                        filtered_df[[text_column, 'category', 'confidence']],
                        use_container_width=True
                    )

                    # Download results
                    csv = df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results as CSV",
                        data=csv,
                        file_name="hate_speech_analysis_results.csv",
                        mime="text/csv"
                    )

        except Exception as e:
            st.error(f"Error processing file: {e}")


def model_performance():
    """Display model performance metrics."""
    st.header("📈 Model Performance")

    st.write("""
    View comprehensive performance metrics and visualizations for the trained model.
    """)

    # Check for results
    results_dir = '../results'

    if not os.path.exists(results_dir):
        st.warning("No results found. Please train the model first using: python train.py")
        return

    # Get available model results
    result_files = [f for f in os.listdir(results_dir) if f.endswith('_metrics.json')]

    if not result_files:
        st.warning("No model metrics found.")
        return

    # Select model
    model_name = st.selectbox(
        "Select Model:",
        options=[f.replace('_metrics.json', '') for f in result_files]
    )

    # Load metrics
    import json
    metrics_path = os.path.join(results_dir, f'{model_name}_metrics.json')

    with open(metrics_path, 'r') as f:
        metrics = json.load(f)

    # Display metrics
    st.subheader("📊 Overall Performance")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Accuracy", f"{metrics['accuracy']:.4f}")

    with col2:
        st.metric("Precision", f"{metrics['precision']:.4f}")

    with col3:
        st.metric("Recall", f"{metrics['recall']:.4f}")

    with col4:
        st.metric("F1 Score", f"{metrics['f1_score']:.4f}")

    # Per-class metrics
    st.subheader("Per-Class Performance")

    class_names = ['Hate Speech', 'Offensive Language', 'Neutral']
    per_class_df = pd.DataFrame({
        'Class': class_names,
        'Precision': metrics['precision_per_class'],
        'Recall': metrics['recall_per_class'],
        'F1 Score': metrics['f1_per_class']
    })

    st.dataframe(per_class_df, use_container_width=True)

    # Visualizations
    col1, col2 = st.columns(2)

    with col1:
        # Confusion matrix
        cm_path = os.path.join(results_dir, f'{model_name}_confusion_matrix.png')
        if os.path.exists(cm_path):
            st.subheader("Confusion Matrix")
            st.image(cm_path, use_column_width=True)

    with col2:
        # ROC curves
        roc_path = os.path.join(results_dir, f'{model_name}_roc_curves.png')
        if os.path.exists(roc_path):
            st.subheader("ROC Curves")
            st.image(roc_path, use_column_width=True)

    # Feature importance
    fi_path = os.path.join(results_dir, f'{model_name}_feature_importance.png')
    if os.path.exists(fi_path):
        st.subheader("Top Features")
        st.image(fi_path, use_column_width=True)


def about_page():
    """About page with project information."""
    st.header("ℹ️ About This Project")

    st.markdown("""
    ## Hate Speech Detection System

    ### 🎓 Academic Project
    - **Institution**: Jaypee Institute of Information Technology (JIIT), Noida
    - **Program**: B.Tech
    - **Project Type**: Machine Learning / Natural Language Processing

    ### 🎯 Project Objective
    To develop an intelligent system that can automatically classify text content into three categories:
    - **Hate Speech**: Content targeting specific groups with hateful language
    - **Offensive Language**: Content with profanity or insults
    - **Neutral**: Normal, non-offensive content

    ### 🛠️ Technologies Used
    - **Language**: Python 3.8+
    - **ML Libraries**: Scikit-learn, NLTK
    - **Web Framework**: Streamlit
    - **Visualization**: Matplotlib, Seaborn, Plotly
    - **Models**: Logistic Regression, Random Forest, SVM

    ### 📊 Features
    ✅ Real-time text classification
    ✅ Confidence score display
    ✅ Batch processing for multiple texts
    ✅ Comprehensive performance metrics
    ✅ Feature importance analysis
    ✅ Interactive visualizations
    ✅ Export results to CSV

    ### 📚 Dataset
    The system is trained on the **Hate Speech and Offensive Language Dataset** from Kaggle,
    containing thousands of labeled tweets.

    ### ⚠️ Disclaimer
    This system is designed for educational and research purposes. It should not be used as the
    sole method for content moderation without human oversight. The model's predictions may not
    always be accurate and should be validated appropriately.

    ### 🔗 Resources
    - [Kaggle Dataset](https://www.kaggle.com/datasets/mrmorj/hate-speech-and-offensive-language-dataset)
    - [NLTK Documentation](https://www.nltk.org/)
    - [Scikit-learn Documentation](https://scikit-learn.org/)
    - [Streamlit Documentation](https://docs.streamlit.io/)

    ---

    **Built with ❤️ for JIIT Noida B.Tech Project**
    """)


if __name__ == "__main__":
    main()
