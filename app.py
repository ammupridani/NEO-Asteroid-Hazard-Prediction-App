import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="NEO Asteroid Hazard Prediction",
    page_icon="☄️",
    layout="wide",
)

# ---------------- CUSTOM DESIGN ----------------
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b1020;
        color: white;
    }
    [data-testid="stSidebar"] {
        background-color: #11182b;
    }
    .metric-card {
        background: linear-gradient(135deg, #1c2541, #252044);
        padding: 22px;
        border-radius: 15px;
        border: 1px solid #5145a0;
        text-align: center;
    }
    .metric-card h2 {
        color: #a78bfa;
        font-size: 30px;
    }
    .metric-card p {
        color: #d1d5db;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------- SESSION STATE ----------------
if "df" not in st.session_state:
    st.session_state.df = None

FEATURES = [
    "est_diameter_min",
    "est_diameter_max",
    "relative_velocity",
    "miss_distance",
    "absolute_magnitude",
]
TARGET = "hazardous"

def prepare_target(series):
    """Convert common boolean target representations into True/False."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype("boolean")
    normalized = series.astype(str).str.strip().str.lower()
    mapping = {
        "true": True, "1": True, "yes": True, "hazardous": True,
        "false": False, "0": False, "no": False, "non-hazardous": False,
        "non hazardous": False,
    }
    return normalized.map(mapping).astype("boolean")

# ---------------- SIDEBAR ----------------
st.sidebar.title("☄️ NEO PROJECT")
st.sidebar.caption("ASTEROID HAZARD PREDICTION")
page = st.sidebar.radio(
    "NAVIGATION",
    ["Dashboard", "Data Overview", "Model Analysis", "ANN Analysis", "Prediction", "About"],
)
st.sidebar.markdown("---")
st.sidebar.success("Application Online")
st.sidebar.caption("Machine Learning | Deep Learning")

# ---------------- HEADER ----------------
st.title("☄️ NEO Asteroid Hazard Prediction")
st.caption(
    "Near-Earth Object Classification Using Machine Learning "
    "& Artificial Neural Networks"
)
st.divider()

# ---------------- DASHBOARD ----------------
if page == "Dashboard":
    st.subheader("📊 Project Dashboard")

    uploaded_file = st.file_uploader("Upload NEO Dataset", type=["csv"])

    if uploaded_file is not None:
        try:
            st.session_state.df = pd.read_csv(uploaded_file)
            # A new dataset means previously trained models are no longer valid.
            for key in ["model_results", "trained_models", "X_test", "y_test", "ann_metrics", "ann_model", "ann_X_test", "ann_y_test"]:
                st.session_state.pop(key, None)
            st.success("Dataset uploaded successfully!")
        except Exception as exc:
            st.error(f"Could not read the CSV file: {exc}")

    df = st.session_state.df

    if df is not None:
        c1, c2, c3, c4 = st.columns(4)
        metrics = [
            ("Dataset Records", f"{len(df):,}"),
            ("Total Columns", f"{len(df.columns)}"),
            ("Missing Values", f"{int(df.isnull().sum().sum()):,}"),
            ("Duplicate Rows", f"{int(df.duplicated().sum()):,}"),
        ]

        for col, (title, value) in zip([c1, c2, c3, c4], metrics):
            with col:
                st.markdown(
                    f'<div class="metric-card"><p>{title}</p><h2>{value}</h2></div>',
                    unsafe_allow_html=True,
                )

        st.markdown("### 📋 Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)
        st.markdown("### 📈 Dataset Information")
        st.dataframe(
            pd.DataFrame({
                "Column": df.columns,
                "Data Type": df.dtypes.astype(str).values,
            }),
            use_container_width=True,
        )
    else:
        st.info("Upload your NEO CSV dataset to get started.")
        st.markdown(
            """
            ### Welcome to NEO Asteroid Hazard Prediction!
            Explore Near-Earth Objects using machine learning.

            **Available Modules**
            - Dataset Exploration
            - Data Analysis
            - Model Comparison
            - Artificial Neural Network overview
            - Hazard Prediction
            """
        )

# ---------------- DATA OVERVIEW ----------------
elif page == "Data Overview":
    st.header("📊 Data Overview")
    df = st.session_state.df

    if df is None:
        st.warning("Upload the dataset from Dashboard first.")
    else:
        st.subheader("Statistical Summary")
        st.dataframe(df.describe(include="all").transpose(), use_container_width=True)

        st.subheader("Missing Values")
        missing = df.isnull().sum()
        st.bar_chart(missing)

        numeric_df = df.select_dtypes(include=np.number)
        if not numeric_df.empty:
            st.subheader("Correlation Heatmap")
            fig = px.imshow(
                numeric_df.corr(),
                text_auto=True,
                color_continuous_scale="Purples",
                aspect="auto",
            )
            st.plotly_chart(fig, use_container_width=True)

        if TARGET in df.columns:
            st.subheader("Hazardous / Non-hazardous Object Counts")
            st.bar_chart(df[TARGET].astype(str).value_counts())

# ---------------- MODEL ANALYSIS ----------------
elif page == "Model Analysis":
    st.header("🤖 Model Analysis")
    st.write("Train and compare machine learning models.")

    df = st.session_state.df
    if df is None:
        st.warning("Please upload neo.csv from Dashboard first.")
    elif not all(col in df.columns for col in FEATURES + [TARGET]):
        st.error("The uploaded dataset is missing one or more required columns.")
        st.write("Required columns:", FEATURES + [TARGET])
    else:
        st.subheader("Dataset Preparation")
        st.write(f"Total records: {len(df):,}")
        st.write(f"Features selected: {len(FEATURES)}")

        test_size = st.slider(
            "Test dataset percentage",
            min_value=10,
            max_value=40,
            value=20,
            key="model_test_size",
        )

        if st.button("🚀 Train Models", type="primary"):
            try:
                X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
                y = prepare_target(df[TARGET])
                valid_rows = X.notna().all(axis=1) & y.notna()
                X = X.loc[valid_rows]
                y = y.loc[valid_rows].astype(bool)

                if y.nunique() < 2:
                    st.error("The target column must contain both hazardous and non-hazardous examples.")
                else:
                    X_train, X_test, y_train, y_test = train_test_split(
                        X,
                        y,
                        test_size=test_size / 100,
                        random_state=42,
                        stratify=y,
                    )

                    models = {
                        "Logistic Regression": Pipeline([
                            ("scaler", StandardScaler()),
                            ("model", LogisticRegression(
                                class_weight="balanced",
                                max_iter=1000,
                            )),
                        ]),
                        "Decision Tree": DecisionTreeClassifier(
                            class_weight="balanced",
                            random_state=42,
                        ),
                        "Random Forest": RandomForestClassifier(
                            n_estimators=100,
                            class_weight="balanced",
                            random_state=42,
                            n_jobs=-1,
                        ),
                    }

                    results = []
                    progress = st.progress(0)
                    status = st.empty()

                    for i, (name, model) in enumerate(models.items()):
                        status.write(f"Training {name}...")
                        model.fit(X_train, y_train)
                        predictions = model.predict(X_test)

                        results.append({
                            "Model": name,
                            "Accuracy": accuracy_score(y_test, predictions),
                            "Precision": precision_score(y_test, predictions, zero_division=0),
                            "Recall": recall_score(y_test, predictions, zero_division=0),
                            "F1 Score": f1_score(y_test, predictions, zero_division=0),
                        })
                        progress.progress((i + 1) / len(models))

                    st.session_state["model_results"] = pd.DataFrame(results)
                    st.session_state["trained_models"] = models
                    st.session_state["X_test"] = X_test
                    st.session_state["y_test"] = y_test
                    status.success("All models trained successfully!")

            except Exception as exc:
                st.error(f"Model training failed: {exc}")

        if "model_results" in st.session_state:
            st.subheader("📊 Model Performance Comparison")
            results_df = st.session_state["model_results"]
            st.dataframe(results_df, use_container_width=True)

            st.subheader("Model Performance Chart")
            chart_data = results_df.set_index("Model")
            st.bar_chart(chart_data[["Accuracy", "Precision", "Recall", "F1 Score"]])

            selected_model = st.selectbox(
                "View confusion matrix for",
                list(st.session_state["trained_models"].keys()),
            )
            model = st.session_state["trained_models"][selected_model]
            y_pred = model.predict(st.session_state["X_test"])
            cm = confusion_matrix(st.session_state["y_test"], y_pred)
            st.write("Confusion matrix (rows = actual, columns = predicted)")
            st.dataframe(
                pd.DataFrame(
                    cm,
                    index=["Actual: Not Hazardous", "Actual: Hazardous"],
                    columns=["Predicted: Not Hazardous", "Predicted: Hazardous"],
                )
            )

# ---------------- ANN ANALYSIS ----------------
elif page == "ANN Analysis":
    st.header("🧠 Artificial Neural Network Analysis")
    st.write(
        "Train a feed-forward Artificial Neural Network (ANN) using a "
        "Multi-Layer Perceptron classifier."
    )
    df = st.session_state.df

    if df is None:
        st.warning("Upload the NEO dataset from Dashboard first.")
    elif not all(col in df.columns for col in FEATURES + [TARGET]):
        st.error("The uploaded dataset is missing one or more required columns.")
        st.write("Required columns:", FEATURES + [TARGET])
    else:
        st.subheader("ANN Architecture")
        a, b, c = st.columns(3)
        a.metric("Input layer", "5 features")
        b.metric("Hidden layers", "64 → 32 neurons")
        c.metric("Output layer", "2 classes")
        st.caption(
            "Activation: ReLU | Optimizer: Adam | Loss: Log loss | "
            "Early stopping: Enabled"
        )

        st.info(
            "The ANN uses the same five asteroid features as the machine-learning "
            "models. Numeric features are standardized before training."
        )

        if st.button("🧠 Train Artificial Neural Network", type="primary"):
            try:
                X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
                y = prepare_target(df[TARGET])
                valid_rows = X.notna().all(axis=1) & y.notna()
                X = X.loc[valid_rows]
                y = y.loc[valid_rows].astype(bool)

                if y.nunique() < 2:
                    st.error("The target column must contain both hazardous and non-hazardous examples.")
                else:
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=0.20, random_state=42, stratify=y
                    )
                    ann_model = Pipeline([
                        ("scaler", StandardScaler()),
                        ("ann", MLPClassifier(
                            hidden_layer_sizes=(64, 32),
                            activation="relu",
                            solver="adam",
                            batch_size=256,
                            learning_rate_init=0.001,
                            max_iter=40,
                            early_stopping=True,
                            validation_fraction=0.1,
                            n_iter_no_change=5,
                            random_state=42,
                        )),
                    ])

                    with st.spinner("Training the ANN. This may take a little while for the full dataset..."):
                        ann_model.fit(X_train, y_train)
                        ann_predictions = ann_model.predict(X_test)

                    ann_result = {
                        "Model": "Artificial Neural Network",
                        "Accuracy": accuracy_score(y_test, ann_predictions),
                        "Precision": precision_score(y_test, ann_predictions, zero_division=0),
                        "Recall": recall_score(y_test, ann_predictions, zero_division=0),
                        "F1 Score": f1_score(y_test, ann_predictions, zero_division=0),
                    }
                    st.session_state["ann_model"] = ann_model
                    st.session_state["ann_metrics"] = ann_result
                    st.session_state["ann_X_test"] = X_test
                    st.session_state["ann_y_test"] = y_test
                    if "trained_models" not in st.session_state:
                        st.session_state["trained_models"] = {}
                    st.session_state["trained_models"]["Artificial Neural Network"] = ann_model
                    st.success("Artificial Neural Network trained successfully!")
            except Exception as exc:
                st.error(f"ANN training failed: {exc}")

        if "ann_metrics" in st.session_state:
            st.subheader("📊 ANN Performance")
            result = st.session_state["ann_metrics"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Accuracy", f"{result['Accuracy']:.4f}")
            m2.metric("Precision", f"{result['Precision']:.4f}")
            m3.metric("Recall", f"{result['Recall']:.4f}")
            m4.metric("F1 Score", f"{result['F1 Score']:.4f}")

            st.subheader("ANN Confusion Matrix")
            ann_pred = st.session_state["ann_model"].predict(st.session_state["ann_X_test"])
            ann_cm = confusion_matrix(st.session_state["ann_y_test"], ann_pred)
            st.dataframe(
                pd.DataFrame(
                    ann_cm,
                    index=["Actual: Not Hazardous", "Actual: Hazardous"],
                    columns=["Predicted: Not Hazardous", "Predicted: Hazardous"],
                ),
                use_container_width=True,
            )
            fitted_ann = st.session_state["ann_model"].named_steps["ann"]
            st.write(f"Training iterations completed: **{fitted_ann.n_iter_}**")
            st.caption(
                "Metrics are calculated on a held-out test set. This is an educational "
                "classification model, not an official asteroid warning system."
            )

# ---------------- PREDICTION ----------------
elif page == "Prediction":
    st.header("🔮 Asteroid Hazard Prediction")
    if "trained_models" not in st.session_state:
        st.info("Upload the dataset and train the models in Model Analysis first.")
    else:
        model_name = st.selectbox(
            "Choose a trained model",
            list(st.session_state["trained_models"].keys()),
        )
        st.write("Enter the asteroid characteristics:")
        with st.form("asteroid_prediction_form"):
            values = {}
            labels = {
                "est_diameter_min": "Estimated minimum diameter (km)",
                "est_diameter_max": "Estimated maximum diameter (km)",
                "relative_velocity": "Relative velocity (km/s)",
                "miss_distance": "Miss distance (km)",
                "absolute_magnitude": "Absolute magnitude",
            }
            for feature in FEATURES:
                values[feature] = st.number_input(
                    labels[feature],
                    value=0.0,
                    format="%.6f",
                )
            submitted = st.form_submit_button("Predict Hazard")

        if submitted:
            input_df = pd.DataFrame([values], columns=FEATURES)
            prediction = st.session_state["trained_models"][model_name].predict(input_df)[0]
            if bool(prediction):
                st.error("Prediction: Potentially Hazardous")
            else:
                st.success("Prediction: Not Classified as Hazardous")

        st.caption(
            "Educational model output only. This application is not an official "
            "asteroid monitoring or warning system."
        )

# ---------------- ABOUT ----------------
elif page == "About":
    st.header("ℹ️ About This Project")
    st.markdown(
        """
        ### ☄️ NEO Asteroid Hazard Prediction

        An educational application for classifying Near-Earth Objects
        using physical and orbital characteristics.

        **Technologies Used**
        - Python and Streamlit
        - Pandas and NumPy
        - Plotly
        - Scikit-learn (Logistic Regression, Decision Tree, Random Forest, and MLP-based ANN)

        **Project Goal**

        To explore the dataset and compare machine-learning models and an
        Artificial Neural Network that classify Near-Earth Objects as
        hazardous or non-hazardous.

        **Note:** Predictions are for educational purposes and must not
        be used as official astronomical warnings.
        """
    )
