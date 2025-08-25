import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

# --- Streamlit page setup ---
st.set_page_config(
    page_title="Steel Industry Load Prediction",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.main-header {font-size: 3rem;font-weight: bold;text-align: center; color: #1f77b4;margin-bottom: 2rem;}
.sub-header {font-size: 1.5rem;font-weight: bold;color: #ff7f0e;margin: 1rem 0;}
.metric-card {background-color: #f0f2f6;padding: 1rem;border-radius: 0.5rem; border-left: 4px solid #1f77b4;}
</style>
""", unsafe_allow_html=True)

# --- Main Navigation ---
def main():
    st.markdown('<h1 class="main-header">🏭 Steel Industry Load Prediction</h1>', unsafe_allow_html=True)
    st.markdown("**Predict Load Types (Light, Medium, Maximum) using Machine Learning**")
    page = st.sidebar.radio(
        "Choose a page:",
        ["📊 Data Overview", "🔧 Data Preprocessing", "🤖 Model Training", "📈 Model Comparison", "🎯 Prediction", "🧾 Model Analysis"]
    )
    if page == "📊 Data Overview":
        show_data_overview()
    elif page == "🔧 Data Preprocessing":
        show_preprocessing()
    elif page == "🤖 Model Training":
        show_model_training()
    elif page == "📈 Model Comparison":
        show_model_comparison()
    elif page == "🎯 Prediction":
        show_prediction()
    elif page == "🧾 Model Analysis":
        show_model_analysis()

# --- 1. DATA OVERVIEW ---
def show_data_overview():
    # File uploader only shown here; all other steps use the stored data in session_state.
    uploaded_file = st.file_uploader("Upload your Steel Industry dataset (CSV)", type=['csv'])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        # Data Cleaning: Remove duplicates, drop 'date', show stats.
        df = df.drop_duplicates()
        if 'date' in df.columns:
            df = df.drop(columns=['date'])
        # Report missing values for each column.
        missing_info = df.isna().sum()
        if missing_info.sum() > 0:
            st.warning(f"Missing values found. Will be handled in preprocessing.")
        st.session_state['raw_data'] = df

        # --- Show stats and sample ---
        st.metric("Records", len(df))
        st.metric("Features", len(df.columns) - 1)
        st.metric("Target Classes", df['Load_Type'].nunique())
        st.metric("Memory Usage (MB)", f"{df.memory_usage().sum() / 1024**2:.1f}")
        st.subheader("Sample Data")
        st.dataframe(df.head(5))
        st.subheader("Summary Statistics")
        st.dataframe(df.describe(include='all'), use_container_width=True)
        # --- Target Variable Distribution ---
        st.subheader("Target Distribution")
        fig = px.pie(df, names='Load_Type', title="Load Type Distribution")
        st.plotly_chart(fig)
        fig = px.bar(df['Load_Type'].value_counts(), title="Load Type Count")
        st.plotly_chart(fig)

        # --- Correlation heatmap ---
        st.subheader("Feature Correlation Heatmap")
        num_cols = df.select_dtypes(include=[np.number]).columns
        if len(num_cols) > 1:
            fig2, ax2 = plt.subplots(figsize=(8, 6))
            sns.heatmap(df[num_cols].corr(), annot=True, cmap='coolwarm', ax=ax2)
            st.pyplot(fig2)
    else:
        st.info("Please upload your dataset.")

# --- 2. DATA PREPROCESSING ---
def show_preprocessing():
    if 'raw_data' not in st.session_state:
        st.warning("Please upload data in Data Overview first.")
        return
    df = st.session_state['raw_data'].copy()
    # --- User options ---
    with st.expander("Preprocessing Options", expanded=True):
        remove_missing = st.selectbox("Handle missing values:", ["Drop", "Fill Numeric with Mean", "Fill Numeric with Median"])
        encode_categorical = st.checkbox("Encode categorical features", value=True)
        scale_numeric = st.checkbox("Scale numerical features", value=True)

    # --- Apply preprocessing ---
    if st.button("Run Preprocessing"):
        # Fill missing if selected
        if remove_missing == "Drop":
            df_clean = df.dropna()
        else:
            for col in df.select_dtypes(include=[np.number]).columns:
                if remove_missing == "Fill Numeric with Mean":
                    df[col] = df[col].fillna(df[col].mean())
                else:
                    df[col] = df[col].fillna(df[col].median())
            for col in df.select_dtypes(include=[object]).columns:
                df[col] = df[col].fillna(df[col].mode()[0])
        # Separate X, y
        X, y = df_clean.drop(columns=["Load_Type"]), df_clean["Load_Type"] if 'Load_Type' in df_clean.columns else df["Load_Type"]
        # Encode categoricals
        cat_cols = X.select_dtypes(include='object').columns
        encoders = {}
        if encode_categorical:
            for col in cat_cols:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col])
                encoders[col] = le
        # Encode target
        le_target = LabelEncoder()
        y_enc = le_target.fit_transform(y)
        # Scale numeric features
        scaler = None
        if scale_numeric:
            scaler = StandardScaler()
            X[X.columns] = scaler.fit_transform(X)
        # Split
        X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=0.2, random_state=42, stratify=y_enc)
        # Maintain in session_state
        st.session_state.update({
            'X_train': X_train, 'X_test': X_test, 'y_train': y_train, 'y_test': y_test,
            'feature_names': X.columns.tolist(), 'categorical_encoders': encoders, 'scaler': scaler, 'target_encoder': le_target
        })
        st.success(f"Preprocessing done. Train samples: {len(X_train)}, Test samples: {len(X_test)}")
        st.dataframe(X_train.head())

# --- 3. MODEL TRAINING ---
def show_model_training():
    if 'X_train' not in st.session_state:
        st.warning("Preprocess the data first.")
        return
    X_train, y_train, X_test, y_test = st.session_state['X_train'], st.session_state['y_train'], st.session_state['X_test'], st.session_state['y_test']
    st.subheader("Select Models")
    model_choices = st.multiselect("Choose models", ["Logistic Regression", "Random Forest", "XGBoost", "SVM", "Gradient Boosting"],
                                  default=["Logistic Regression", "Random Forest", "XGBoost"])
    models = {
        "Logistic Regression": LogisticRegression(max_iter=5000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric="mlogloss"),
        "SVM": SVC(probability=True, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42)
    }
    if st.button("Train Models"):
        trained = {}
        metrics = []
        reports = {}
        confusion = {}
        progress = st.progress(0)
        for i, key in enumerate(model_choices):
            model = models[key]
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            pr, rc, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted", zero_division=0)
            metrics.append([key, acc, pr, rc, f1])
            conf = confusion_matrix(y_test, y_pred)
            confusion[key] = conf
            reports[key] = classification_report(y_test, y_pred, target_names=st.session_state['target_encoder'].classes_)
            trained[key] = model
            progress.progress((i+1)/len(model_choices))
        st.session_state['trained_models'] = trained
        st.session_state['reports'] = reports
        st.session_state['confusion_matrices'] = confusion
        st.session_state['metrics'] = metrics
        st.success("Models Trained!")
        df_results = pd.DataFrame(metrics, columns=["Model", "Accuracy", "Precision", "Recall", "F1"]).set_index("Model")
        st.dataframe(df_results.style.highlight_max(axis=0), use_container_width=True)

# --- 4. MODEL COMPARISON ---
def show_model_comparison():
    if 'metrics' not in st.session_state or 'trained_models' not in st.session_state:
        st.warning("Train models first.")
        return
    st.subheader("Model Comparison")
    df_metrics = pd.DataFrame(st.session_state['metrics'], columns=["Model", "Accuracy", "Precision", "Recall", "F1"])
    fig = px.bar(df_metrics, x="Model", y=["Accuracy", "Precision", "Recall", "F1"], barmode="group")
    st.plotly_chart(fig)
    # Detailed confusion matrix display
    st.subheader("Confusion Matrix & Classification Report")
    model_sel = st.selectbox("Select model for details", list(st.session_state['trained_models'].keys()))
    conf = st.session_state['confusion_matrices'][model_sel]
    fig2, ax2 = plt.subplots()
    sns.heatmap(conf, annot=True, fmt="d", cmap="Blues", ax=ax2,
                xticklabels=st.session_state['target_encoder'].classes_,
                yticklabels=st.session_state['target_encoder'].classes_)
    st.pyplot(fig2)
    st.code(st.session_state['reports'][model_sel])

# --- 5. PREDICTION UI ---
def show_prediction():
    if 'trained_models' not in st.session_state:
        st.warning("Train the models first.")
        return
    selected_model = st.selectbox("Select model for prediction", list(st.session_state['trained_models'].keys()))
    features = st.session_state['feature_names']
    encoders = st.session_state['categorical_encoders']
    scaler = st.session_state['scaler']
    model = st.session_state['trained_models'][selected_model]
    target_encoder = st.session_state['target_encoder']
    sample_df = {}
    for col in features:
        if col in encoders:
            options = encoders[col].classes_
            val = st.selectbox(f"{col}", options)
            sample_df[col] = encoders[col].transform([val])[0]
        else:
            v = st.number_input(f"{col}", value=0.0)
            sample_df[col] = v
    # Button for prediction
    if st.button("Predict Load Type"):
        df_pred = pd.DataFrame([sample_df])
        if scaler:
            df_pred[df_pred.columns] = scaler.transform(df_pred)
        result = model.predict(df_pred)[0]
        label = target_encoder.inverse_transform([result])[0]
        st.success(f"Predicted Load Type: {label}")
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(df_pred)[0]
            # Format as nice bar chart
            prob_df = pd.DataFrame({"Load Type": target_encoder.classes_, "Probability": proba})
            st.bar_chart(prob_df.set_index("Load Type"))

# --- 6. MODEL ANALYSIS ---
def show_model_analysis():
    if 'trained_models' not in st.session_state:
        st.warning("Train models first.")
        return
    model_name = st.selectbox("Select model for analysis", list(st.session_state['trained_models'].keys()))
    model = st.session_state['trained_models'][model_name]
    st.subheader(f"Model: {model_name}")
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        names = st.session_state['feature_names']
        df_imp = pd.DataFrame({'Feature': names, 'Importance': importances}).sort_values("Importance", ascending=False)
        fig = px.bar(df_imp, x="Importance", y="Feature", orientation="h", title="Feature Importances")
        st.plotly_chart(fig)
    st.json(model.get_params())

if __name__ == "__main__":
    main()
