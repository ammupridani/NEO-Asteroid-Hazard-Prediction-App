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
import joblib
from pathlib import Path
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
            for key in ["model_results", "trained_models", "X_test", "y_test", "ann_metrics", "ann_model", "ann_scaler", "ann_history", "ann_X_test", "ann_y_test", "ann_training_summary"]:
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
    st.header("🧠 TensorFlow / Keras Artificial Neural Network")
    st.write(
        "Train a binary-classification ANN with TensorFlow/Keras using the "
        "five selected Near-Earth Object features."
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
        c.metric("Output layer", "1 sigmoid neuron")
        st.caption("ReLU | Adam | Binary crossentropy | Dropout | ModelCheckpoint | EarlyStopping")
        st.info(
            "Features are standardized using a scaler fitted only on the training data. "
            "The target is binary: hazardous (1) or non-hazardous (0)."
        )

        dropout_rate = st.slider(
            "Dropout rate (experiment with 0.2, 0.3 and 0.4)",
            min_value=0.0, max_value=0.6, value=0.3, step=0.1,
            help="Dropout randomly disables a fraction of neurons during training to help reduce overfitting."
        )
        epochs = st.slider("Maximum epochs", 10, 100, 40, 5)
        batch_size = st.selectbox("Batch size", [64, 128, 256, 512], index=2)

        if st.button("🧠 Train TensorFlow/Keras ANN", type="primary"):
            try:
                import tensorflow as tf
                from tensorflow import keras
                from tensorflow.keras import layers
                from sklearn.utils.class_weight import compute_class_weight

                X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
                y = prepare_target(df[TARGET])
                valid_rows = X.notna().all(axis=1) & y.notna()
                X = X.loc[valid_rows].astype("float32")
                y = y.loc[valid_rows].astype("int32")

                if y.nunique() < 2:
                    st.error("The target column must contain both hazardous and non-hazardous examples.")
                else:
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=0.20, random_state=42, stratify=y
                    )

                    scaler = StandardScaler()
                    X_train_scaled = scaler.fit_transform(X_train).astype("float32")
                    X_test_scaled = scaler.transform(X_test).astype("float32")

                    class_values = np.array([0, 1])
                    weights = compute_class_weight(
                        class_weight="balanced", classes=class_values, y=y_train.to_numpy()
                    )
                    class_weight = {int(label): float(weight) for label, weight in zip(class_values, weights)}

                    tf.keras.utils.set_random_seed(42)
                    model = keras.Sequential([
                        keras.Input(shape=(len(FEATURES),), name="asteroid_features"),
                        layers.Dense(64, activation="relu", name="hidden_64"),
                        layers.Dropout(dropout_rate, name="dropout_1"),
                        layers.Dense(32, activation="relu", name="hidden_32"),
                        layers.Dropout(dropout_rate, name="dropout_2"),
                        layers.Dense(1, activation="sigmoid", name="hazard_probability"),
                    ], name="NEO_Hazard_ANN")

                    model.compile(
                        optimizer=keras.optimizers.Adam(learning_rate=0.001),
                        loss="binary_crossentropy",
                        metrics=[keras.metrics.BinaryAccuracy(name="accuracy"),
                                 keras.metrics.Precision(name="precision"),
                                 keras.metrics.Recall(name="recall")],
                    )

                    model_path = Path("ann_model.keras")
                    callbacks = [
                        keras.callbacks.ModelCheckpoint(
                            filepath=str(model_path), monitor="val_loss",
                            save_best_only=True, mode="min", verbose=0,
                        ),
                        keras.callbacks.EarlyStopping(
                            monitor="val_loss", patience=7,
                            restore_best_weights=True, mode="min", verbose=1,
                        ),
                    ]

                    progress_text = st.empty()
                    progress_text.info("Training TensorFlow/Keras ANN. Please wait...")
                    history = model.fit(
                        X_train_scaled, y_train.to_numpy(),
                        validation_split=0.15,
                        epochs=epochs,
                        batch_size=batch_size,
                        callbacks=callbacks,
                        class_weight=class_weight,
                        verbose=0,
                    )

                    # Load the best checkpoint, then save the final best model and scaler.
                    best_model = keras.models.load_model(model_path)
                    best_model.save(model_path)
                    joblib.dump(scaler, "scaler.pkl")

                    probabilities = best_model.predict(X_test_scaled, verbose=0).ravel()
                    predictions = (probabilities >= 0.5).astype("int32")
                    y_test_array = y_test.to_numpy().astype("int32")
                    ann_result = {
                        "Accuracy": accuracy_score(y_test_array, predictions),
                        "Precision": precision_score(y_test_array, predictions, zero_division=0),
                        "Recall": recall_score(y_test_array, predictions, zero_division=0),
                        "F1 Score": f1_score(y_test_array, predictions, zero_division=0),
                    }

                    st.session_state["ann_model"] = best_model
                    st.session_state["ann_scaler"] = scaler
                    st.session_state["ann_metrics"] = ann_result
                    st.session_state["ann_history"] = pd.DataFrame(history.history)
                    st.session_state["ann_X_test"] = X_test_scaled
                    st.session_state["ann_y_test"] = y_test_array
                    st.session_state["ann_training_summary"] = {
                        "epochs_completed": len(history.history["loss"]),
                        "dropout_rate": dropout_rate,
                        "batch_size": batch_size,
                        "class_weight": class_weight,
                    }
                    st.session_state.setdefault("trained_models", {})["ANN (TensorFlow/Keras)"] = "keras_ann"
                    progress_text.success("TensorFlow/Keras ANN trained successfully. Best model and scaler saved!")

            except ModuleNotFoundError as exc:
                st.error(
                    "TensorFlow is not installed in this Python environment. "
                    "Run: python -m pip install -r requirements.txt, then restart Streamlit. "
                    f"Details: {exc}"
                )
            except Exception as exc:
                st.error(f"ANN training failed: {exc}")

        if "ann_metrics" in st.session_state:
            st.subheader("📊 ANN Test Performance")
            result = st.session_state["ann_metrics"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Accuracy", f"{result['Accuracy']:.4f}")
            m2.metric("Precision", f"{result['Precision']:.4f}")
            m3.metric("Recall", f"{result['Recall']:.4f}")
            m4.metric("F1 Score", f"{result['F1 Score']:.4f}")

            st.subheader("Training and Validation Curves")
            history_df = st.session_state["ann_history"]
            loss_cols = [col for col in ["loss", "val_loss"] if col in history_df.columns]
            metric_cols = [col for col in ["accuracy", "val_accuracy"] if col in history_df.columns]
            if loss_cols:
                st.write("Loss")
                st.line_chart(history_df[loss_cols])
            if metric_cols:
                st.write("Accuracy")
                st.line_chart(history_df[metric_cols])

            st.subheader("ANN Confusion Matrix")
            ann_cm = confusion_matrix(st.session_state["ann_y_test"],
                                      (st.session_state["ann_model"].predict(
                                          st.session_state["ann_X_test"], verbose=0
                                      ).ravel() >= 0.5).astype("int32"))
            st.dataframe(
                pd.DataFrame(
                    ann_cm,
                    index=["Actual: Not Hazardous", "Actual: Hazardous"],
                    columns=["Predicted: Not Hazardous", "Predicted: Hazardous"],
                ), use_container_width=True,
            )
            summary = st.session_state["ann_training_summary"]
            st.write(f"Epochs completed: **{summary['epochs_completed']}**")
            st.write(f"Dropout rate: **{summary['dropout_rate']:.1f}** | Batch size: **{summary['batch_size']}**")
            st.write("Saved files: `ann_model.keras` and `scaler.pkl`")
            st.caption(
                "Metrics are calculated on a held-out test set. This educational model is "
                "not an official asteroid monitoring or warning system."
            )

# ---------------- PREDICTION ----------------
elif page == "Prediction":
    st.header("🔮 Asteroid Hazard Prediction")
    if "trained_models" not in st.session_state or not st.session_state["trained_models"]:
        st.info("Upload the dataset and train at least one model in Model Analysis or ANN Analysis first.")
    else:
        model_options = list(st.session_state["trained_models"].keys())
        model_name = st.selectbox("Choose a trained model", model_options)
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
                values[feature] = st.number_input(labels[feature], value=0.0, format="%.6f")
            submitted = st.form_submit_button("Predict Hazard")

        if submitted:
            input_df = pd.DataFrame([values], columns=FEATURES)
            if model_name == "ANN (TensorFlow/Keras)":
                if "ann_model" not in st.session_state or "ann_scaler" not in st.session_state:
                    st.warning("Train the TensorFlow/Keras ANN in ANN Analysis during this app session first.")
                else:
                    scaled_input = st.session_state["ann_scaler"].transform(input_df).astype("float32")
                    probability = float(st.session_state["ann_model"].predict(scaled_input, verbose=0)[0][0])
                    st.metric("Predicted hazardous probability", f"{probability:.2%}")
                    if probability >= 0.5:
                        st.error("Prediction: Potentially Hazardous")
                    else:
                        st.success("Prediction: Not Classified as Hazardous")
            else:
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
        - Scikit-learn, TensorFlow and Keras (Logistic Regression, Decision Tree, Random Forest and ANN)

        **Project Goal**

        To explore the dataset and compare machine-learning models and an
        Artificial Neural Network that classify Near-Earth Objects as
        hazardous or non-hazardous.

        **Note:** Predictions are for educational purposes and must not
        be used as official astronomical warnings.
        """
    )
