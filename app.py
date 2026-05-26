import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="SVC Iris Classification",
    page_icon="🌸",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

.main {
    background-color: #0f172a;
    color: white;
}

h1,h2,h3 {
    color: #38bdf8;
    text-align: center;
}

.stButton>button {
    width: 100%;
    border-radius: 12px;
    height: 3em;
    font-size: 18px;
    font-weight: bold;
    background-color: #2563eb;
    color: white;
    border: none;
}

.stButton>button:hover {
    background-color: #1d4ed8;
}

div[data-testid="metric-container"] {
    background-color: #1e293b;
    border: 2px solid #38bdf8;
    padding: 15px;
    border-radius: 15px;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.title("🌸 Support Vector Classification - Iris Dataset")

st.write("""
This project uses the **Iris Dataset** from Scikit-learn to classify flowers using:

- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

### Classes
- Setosa
- Versicolor
- Virginica
""")

# ---------------- LOAD DATASET ----------------
iris = load_iris()

X = iris.data
y = iris.target

feature_names = iris.feature_names
target_names = iris.target_names

df = pd.DataFrame(X, columns=feature_names)
df["species"] = y

# ---------------- SHOW DATASET ----------------
st.subheader("📋 Iris Dataset")

st.dataframe(df.head(20), use_container_width=True)

# ---------------- TRAIN TEST SPLIT ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------- MODEL ----------------
model = SVC(kernel='rbf', probability=True)

model.fit(X_train, y_train)

# ---------------- PREDICTIONS ----------------
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

# ---------------- METRICS ----------------
st.subheader("📊 Model Performance")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Accuracy", f"{accuracy*100:.2f}%")

with col2:
    st.metric("Training Rows", len(X_train))

with col3:
    st.metric("Testing Rows", len(X_test))

# ---------------- USER INPUT ----------------
st.subheader("🔮 Predict Flower Species")

col1, col2 = st.columns(2)

with col1:
    sepal_length = st.slider(
        "Sepal Length",
        4.0,
        8.0,
        5.4
    )

    petal_length = st.slider(
        "Petal Length",
        1.0,
        7.0,
        3.5
    )

with col2:
    sepal_width = st.slider(
        "Sepal Width",
        2.0,
        5.0,
        3.4
    )

    petal_width = st.slider(
        "Petal Width",
        0.1,
        3.0,
        1.0
    )

# ---------------- PREDICT BUTTON ----------------
if st.button("Predict Flower"):

    input_data = [[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]]

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data).max()

    flower_name = target_names[prediction]

    st.success(
        f"🌸 Predicted Flower: {flower_name.upper()}"
    )

    st.info(
        f"Prediction Confidence: {probability:.2f}"
    )

# ---------------- VISUALIZATION ----------------
st.subheader("📈 Iris Data Visualization")

fig, ax = plt.subplots(figsize=(8,5))

scatter = ax.scatter(
    df["sepal length (cm)"],
    df["petal length (cm)"],
    c=df["species"]
)

ax.set_xlabel("Sepal Length", fontsize=12)
ax.set_ylabel("Petal Length", fontsize=12)
ax.set_title("Iris Dataset Classification", fontsize=14)

legend1 = ax.legend(
    scatter.legend_elements()[0],
    target_names,
    title="Species"
)

ax.add_artist(legend1)

st.pyplot(fig)

# ---------------- CLASSIFICATION REPORT ----------------
st.subheader("📄 Classification Report")

report = classification_report(
    y_test,
    y_pred,
    target_names=target_names
)

st.text(report)

# ---------------- FOOTER ----------------
st.markdown("---")
st.markdown("Built with Streamlit + Scikit-learn + Iris Dataset")