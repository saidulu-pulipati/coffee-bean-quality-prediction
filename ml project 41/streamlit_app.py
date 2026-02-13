import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc, RocCurveDisplay
from sklearn.preprocessing import StandardScaler
import joblib
import os
from io import BytesIO


@st.cache_data
def load_data(path: str):
    df = pd.read_csv(path, index_col=0)
    return df


def main():
    st.title("Coffee Quality Explorer & Predictor")
    st.markdown("Simple Streamlit app to explore the coffee quality dataset and try a baseline Naive Bayes classifier.")

    df = load_data("merged_data_cleaned.csv")

    # Ensure models directory exists and define last model path
    os.makedirs('models', exist_ok=True)
    last_model_path = os.path.join('models', 'last_model.joblib')
    if 'model_loaded' not in st.session_state:
        st.session_state['model_loaded'] = None
        st.session_state['model_features'] = None
        st.session_state['model_scaler'] = None

    # Sidebar controls: explicit load and clear
    if st.sidebar.button('Load saved model'):
        if os.path.exists(last_model_path):
            try:
                pkg = joblib.load(last_model_path)
                if isinstance(pkg, dict):
                    st.session_state['model_loaded'] = pkg.get('model')
                    st.session_state['model_features'] = pkg.get('features')
                    st.session_state['model_scaler'] = pkg.get('scaler')
                else:
                    st.session_state['model_loaded'] = pkg
                    st.session_state['model_features'] = None
                    st.session_state['model_scaler'] = None
                st.sidebar.success(f"Loaded saved model from {last_model_path}")
            except Exception as e:
                st.sidebar.warning(f"Failed to load last model: {e}")
        else:
            st.sidebar.info("No saved model found to load.")

    if st.sidebar.button('Clear saved model'):
        try:
            if os.path.exists(last_model_path):
                os.remove(last_model_path)
            st.session_state['model_loaded'] = None
            st.session_state['model_features'] = None
            st.session_state['model_scaler'] = None
            st.sidebar.success('Cleared saved model')
        except Exception as e:
            st.sidebar.warning(f'Could not clear last model: {e}')

    if st.checkbox("Show raw data"):
        st.dataframe(df.head(200))

    st.sidebar.header("Charts & EDA")
    # Interactive histogram and scatter
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        st.sidebar.subheader("Histogram")
        hist_col = st.sidebar.selectbox("Histogram column", numeric_cols, index=min(0, len(numeric_cols)-1))
        bins = st.sidebar.slider("Bins", 5, 100, 30)
        fig1, ax1 = plt.subplots()
        ax1.hist(df[hist_col].dropna(), bins=bins, color="#4c72b0")
        ax1.set_title(f"Histogram of {hist_col}")
        st.pyplot(fig1)

        st.sidebar.subheader("Scatter plot")
        xcol = st.sidebar.selectbox("X axis", numeric_cols, index=0, key='xcol')
        ycol = st.sidebar.selectbox("Y axis", numeric_cols, index=min(1, len(numeric_cols)-1), key='ycol')
        color_col = st.sidebar.selectbox("Color by (optional)", [None] + df.columns.tolist(), index=0)
        fig2, ax2 = plt.subplots()
        if color_col and color_col in df.columns and not pd.api.types.is_numeric_dtype(df[color_col]):
            sns.scatterplot(data=df, x=xcol, y=ycol, hue=color_col, ax=ax2, palette='tab10', legend='full', alpha=0.8)
        else:
            ax2.scatter(df[xcol], df[ycol], alpha=0.6)
        ax2.set_xlabel(xcol)
        ax2.set_ylabel(ycol)
        ax2.set_title(f"{ycol} vs {xcol}")
        st.pyplot(fig2)

        # Correlation heatmap
        if st.sidebar.checkbox("Show correlation heatmap"):
            corr = df[numeric_cols].corr()
            fig3, ax3 = plt.subplots(figsize=(8, 6))
            sns.heatmap(corr, cmap='coolwarm', center=0, ax=ax3)
            ax3.set_title("Correlation matrix (numeric features)")
            st.pyplot(fig3)

    st.sidebar.header("EDA options")
    if st.sidebar.button("Show dataset summary"):
        st.write(df.describe(include='all'))

    st.header("Modeling")
    st.markdown("Train a classifier to predict whether a coffee is 'good' (Total.Cup.Points above mean).")

    tabs = st.tabs(["Modeling", "Evaluation", "Prediction"])

    with tabs[0]:
        st.subheader("Model training options")
        model_choice = st.selectbox("Model", ['GaussianNB', 'LogisticRegression', 'RandomForest'])
        use_scaler = st.checkbox("Apply StandardScaler to features")
        cv_folds = st.slider("Cross-validation folds (0=none)", min_value=0, max_value=10, value=5)

    # Default sensory features
    default_sensory = ['Aroma','Flavor','Aftertaste','Acidity','Body','Balance','Uniformity','Clean.Cup','Sweetness','Cupper.Points']
    available_features = [c for c in default_sensory if c in df.columns]
    # allow user to select features
    st.sidebar.subheader("Feature selection")
    features = st.sidebar.multiselect("Select features to use for modeling", options=available_features, default=available_features)
    if not features:
        st.error("Select at least one feature for modeling.")
        return

    X = df[features].copy().fillna(df[features].mean())
    if 'Total.Cup.Points' not in df.columns:
        st.error("`Total.Cup.Points` column missing from dataset — cannot create labels.")
        return
    y = (df['Total.Cup.Points'] > df['Total.Cup.Points'].mean()).astype(int)

    test_size = st.sidebar.slider("Test set size (%)", min_value=10, max_value=50, value=30)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size/100.0, random_state=42)

    # Build pipeline components
    def make_model(name):
        if name == 'GaussianNB':
            return GaussianNB()
        if name == 'LogisticRegression':
            return LogisticRegression(max_iter=1000)
        return RandomForestClassifier(n_estimators=200, random_state=42)

    with tabs[0]:
        if st.button("Train model"):
            model = make_model(model_choice)
            Xtr, Xte = X_train.copy(), X_test.copy()
            scaler = None
            if use_scaler:
                scaler = StandardScaler()
                Xtr = scaler.fit_transform(Xtr)
                Xte = scaler.transform(Xte)

            if cv_folds and cv_folds > 1:
                scores = cross_val_score(make_model(model_choice), X, y, cv=cv_folds)
                st.write(f"Cross-val scores (cv={cv_folds}): {scores.round(3)} mean={scores.mean():.3f}")

            model.fit(Xtr, y_train)
            preds = model.predict(Xte)
            acc = accuracy_score(y_test, preds)
            st.success(f"Trained — accuracy on test set: {acc:.3f}")

            sample = pd.DataFrame(Xte, columns=features) if isinstance(Xte, np.ndarray) else Xte.copy()
            sample['pred'] = preds
            sample['truth'] = y_test.values
            st.dataframe(sample.head(20))

            # Save model + scaler + features
            os.makedirs('models', exist_ok=True)
            model_pkg = {'model': model, 'features': features, 'scaler': scaler}
            model_path = os.path.join('models', 'model.joblib')
            joblib.dump(model_pkg, model_path)
            # persist as last model for automatic reload
            try:
                joblib.dump(model_pkg, last_model_path)
                st.write(f"Also saved last model to {last_model_path}")
            except Exception as e:
                st.warning(f"Could not persist last model: {e}")
            st.write(f"Model package saved to {model_path}")
            # make download in-memory to avoid file handle issues
            with open(model_path, 'rb') as f:
                bytes_buf = BytesIO(f.read())
                st.download_button("Download trained model (joblib)", data=bytes_buf, file_name='model.joblib')

    st.header("Load model or train on full data for predictions")
    col1, col2 = st.columns(2)
    with col1:
        uploaded = st.file_uploader("Upload a joblib model", type=['joblib'])
        if uploaded is not None:
            try:
                blob = uploaded.read()
                loaded = joblib.load(BytesIO(blob))
                if isinstance(loaded, dict):
                    st.session_state['model_loaded'] = loaded.get('model')
                    st.session_state['model_features'] = loaded.get('features', features)
                    st.session_state['model_scaler'] = loaded.get('scaler', None)
                else:
                    st.session_state['model_loaded'] = loaded
                    st.session_state['model_features'] = features
                    st.session_state['model_scaler'] = None
                # persist the uploaded model as last_model
                try:
                    with open(last_model_path, 'wb') as fh:
                        fh.write(blob)
                    st.sidebar.success(f"Uploaded model saved to {last_model_path}")
                except Exception as e:
                    st.sidebar.warning(f"Could not save uploaded model: {e}")
                st.success("Model loaded")
            except Exception as e:
                st.error(f"Failed to load uploaded model: {e}")
    with col2:
        if st.button("Train on full dataset and load"):
            m_full = make_model(model_choice)
            Xfull = X.copy()
            scaler_full = None
            if use_scaler:
                scaler_full = StandardScaler()
                Xfull = scaler_full.fit_transform(Xfull)
            m_full.fit(Xfull, y)
            st.session_state['model_loaded'] = m_full
            st.session_state['model_features'] = features
            st.session_state['model_scaler'] = scaler_full
            os.makedirs('models', exist_ok=True)
            p = os.path.join('models', 'model_full.joblib')
            joblib.dump({'model': m_full, 'features': features, 'scaler': scaler_full}, p)
            # persist as last model
            try:
                joblib.dump({'model': m_full, 'features': features, 'scaler': scaler_full}, last_model_path)
                st.write(f"Also saved last model to {last_model_path}")
            except Exception as e:
                st.warning(f"Could not persist last model: {e}")
            st.write(f"Saved: {p}")

    with tabs[2]:
        st.markdown("### Make a prediction (using loaded/trained model)")
        if 'model_loaded' in st.session_state and st.session_state['model_loaded'] is not None:
            used_features = st.session_state.get('model_features', features)
            inputs = {}
            for f in used_features:
                default_val = float(df[f].mean()) if f in df.columns else 0.0
                inputs[f] = st.number_input(f, min_value=0.0, max_value=10.0, value=default_val)
            if st.button("Predict"):
                X_new = np.array([list(inputs.values())])
                mdl = st.session_state['model_loaded']
                scaler_for_pred = st.session_state.get('model_scaler', None)
                if scaler_for_pred is not None:
                    X_new = scaler_for_pred.transform(X_new)
                pred = mdl.predict(X_new)[0]
                prob = float(mdl.predict_proba(X_new)[0].max()) if hasattr(mdl, 'predict_proba') else None
                st.write({"prediction": "good" if pred == 1 else "bad", "probability": prob})
        else:
            st.info("No model loaded. Train a model or upload a joblib file.")

    # Evaluation tab: confusion matrix and ROC using the last trained model if available
    with tabs[1]:
        st.subheader("Evaluation on held-out test set")
        if 'model_loaded' in st.session_state and st.session_state['model_loaded'] is not None:
            mdl = st.session_state['model_loaded']
            scaler_eval = st.session_state.get('model_scaler', None)
            Xte_eval = X_test.copy()
            if scaler_eval is not None:
                Xte_eval = scaler_eval.transform(Xte_eval)
            preds = mdl.predict(Xte_eval)
            cm = confusion_matrix(y_test, preds)
            st.write("Confusion matrix:")
            st.write(cm)
            # ROC
            if hasattr(mdl, 'predict_proba'):
                probs = mdl.predict_proba(Xte_eval)[:, 1]
                fpr, tpr, _ = roc_curve(y_test, probs)
                roc_auc = auc(fpr, tpr)
                figroc, axroc = plt.subplots()
                axroc.plot(fpr, tpr, label=f'ROC (AUC = {roc_auc:.3f})')
                axroc.plot([0, 1], [0, 1], 'k--')
                axroc.set_xlabel('False Positive Rate')
                axroc.set_ylabel('True Positive Rate')
                axroc.set_title('ROC curve')
                axroc.legend()
                st.pyplot(figroc)
        else:
            st.info('No trained model available for evaluation. Train or upload a model first.')


if __name__ == '__main__':
    main()
