import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from knn_library import KNNClassifier
from sklearn.preprocessing import LabelEncoder
import matplotlib.patches as patches

st.set_page_config(page_title="KNN Classifier", layout="wide")
st.title("KNN Classifier Studio")

# -------------------------------
# Initialize session state
# -------------------------------
if 'df' not in st.session_state:
    st.session_state.df = None
if 'knn' not in st.session_state:
    st.session_state.knn = None
if 'label_encoder' not in st.session_state:
    st.session_state.label_encoder = None
if 'x_col' not in st.session_state:
    st.session_state.x_col = None
if 'y_col' not in st.session_state:
    st.session_state.y_col = None
if 'label_col' not in st.session_state:
    st.session_state.label_col = None
if 'training_df' not in st.session_state:
    st.session_state.training_df = None
if 'x_val' not in st.session_state:
    st.session_state.x_val = 0.0
if 'y_val' not in st.session_state:
    st.session_state.y_val = 0.0

# -------------------------------
# File Upload
# -------------------------------
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
if uploaded_file:
    st.session_state.df = pd.read_csv(uploaded_file)
    st.write("Data Preview:")
    st.dataframe(st.session_state.df)

    all_columns = st.session_state.df.columns.tolist()

    # -------------------------------
    # Feature / Label Selection
    # -------------------------------
    st.session_state.x_col = st.selectbox("Select X feature", all_columns, index=0)
    st.session_state.y_col = st.selectbox("Select Y feature", all_columns, index=1)
    st.session_state.label_col = st.selectbox("Select Label column", all_columns, index=2)
    k = st.slider(
        "K value",
        min_value=1,
        max_value=max(1, 10),
        value=3,
        step=1
    )
    metric = st.selectbox("Distance Metric", ["euclidean", "manhattan"])
    

    # -------------------------------
    # Train Model
    # -------------------------------
    if st.button("Train Model"):
        st.session_state.training_df = st.session_state.df[
            [st.session_state.x_col, st.session_state.y_col, st.session_state.label_col]
        ].dropna()

        # Encode categorical features if needed
        for col in [st.session_state.x_col, st.session_state.y_col]:
            if st.session_state.training_df[col].dtype == object:
                le = LabelEncoder()
                st.session_state.training_df[col] = le.fit_transform(st.session_state.training_df[col])

        X = st.session_state.training_df[[st.session_state.x_col, st.session_state.y_col]].values
        y = st.session_state.training_df[st.session_state.label_col].values

        st.session_state.label_encoder = None
        if y.dtype == object:
            st.session_state.label_encoder = LabelEncoder()
            y = st.session_state.label_encoder.fit_transform(y)

        st.session_state.knn = KNNClassifier(k=k, metric=metric)
        st.session_state.knn.fit(X, y)

        st.success(f"Model trained with {len(X)} samples, k={k}, metric={metric}")

# -------------------------------
# Predict New Point + Plot
# -------------------------------
if st.session_state.knn and st.session_state.training_df is not None:
    st.subheader("Predict New Point")

    # Number inputs using session_state
    st.session_state.x_val = st.number_input(f"X ({st.session_state.x_col}) value", value=st.session_state.x_val)
    st.session_state.y_val = st.number_input(f"Y ({st.session_state.y_col}) value", value=st.session_state.y_val)
    plt.figure(figsize=(6, 4))
    classes = st.session_state.training_df[st.session_state.label_col].unique()
    colors = plt.cm.get_cmap("tab10", len(classes))
    for i, cls in enumerate(classes):
        subset = st.session_state.training_df[st.session_state.training_df[st.session_state.label_col] == cls]
        plt.scatter(
            subset[st.session_state.x_col],
            subset[st.session_state.y_col],
            c=[colors(i)],
            alpha=0.6,
            label=f"Class {cls}"
            )
        # Highlight test point

    plt.xlabel(st.session_state.x_col)
    plt.ylabel(st.session_state.y_col)
    plt.title(f"{st.session_state.x_col} vs {st.session_state.y_col}")
    plt.legend()
    plt.grid(True)
    st.pyplot(plt)

if st.button("Predict"):
    test_point = np.array([st.session_state.x_val, st.session_state.y_val])
    pred_class, confidence, neighbors_idx,max_rad = st.session_state.knn.predict(test_point)

    if st.session_state.label_encoder:
        pred_class = st.session_state.label_encoder.inverse_transform([pred_class])[0]

    st.write("Prediction Result:")
    st.write(f"Class: {pred_class}, Confidence: {confidence:.2f}")
    neighbors_data = []
    for idx in neighbors_idx:
        neighbor_row = st.session_state.training_df.iloc[idx][
            [st.session_state.x_col, st.session_state.y_col, st.session_state.label_col]
        ].to_dict()
        distance = np.linalg.norm(test_point - np.array([neighbor_row[st.session_state.x_col], neighbor_row[st.session_state.y_col]]))
        neighbor_row["distance"] = distance
        neighbors_data.append(neighbor_row)

    st.write("K Nearest Neighbors:")
    st.dataframe(pd.DataFrame(neighbors_data))
    max_radius = max(item["distance"] for item in neighbors_data)
    # -------------------------------
    # Scatter plot of training points + test point
    # -------------------------------
    plt.figure(figsize=(6, 4))
    classes = st.session_state.training_df[st.session_state.label_col].unique()
    colors = plt.cm.get_cmap("tab10", len(classes))
    for i, cls in enumerate(classes):
        subset = st.session_state.training_df[st.session_state.training_df[st.session_state.label_col] == cls]
        plt.scatter(
            subset[st.session_state.x_col],
            subset[st.session_state.y_col],
            c=[colors(i)],
            alpha=0.6,
            label=f"Class {cls}"
        )

    # Test point
    plt.scatter(test_point[0], test_point[1], c='red', marker='x', s=100, label="Test point")
    circle = patches.Circle(
    (test_point[0], test_point[1]),  # center
    radius=max_radius,                      # radius (use max_rad or xxx)
    fill=False,                       # just outline
    color='red',
    linestyle='--',
    linewidth=2,
    alpha=0.7
    )
    plt.gca().add_patch(circle)
    plt.xlabel(st.session_state.x_col)
    plt.ylabel(st.session_state.y_col)
    plt.title(f"{st.session_state.x_col} vs {st.session_state.y_col}")
    plt.legend()
    plt.grid(True)
    st.pyplot(plt)
