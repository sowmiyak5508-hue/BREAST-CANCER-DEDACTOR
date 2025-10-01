import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score
import time

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="Breast Cancer Detection", layout="wide", page_icon="💖")

# -----------------------------
# Title & Description
# -----------------------------
st.markdown("<h1 style='text-align:center; color:purple;'>💖 Breast Cancer Detection App</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Predict whether a breast tumor is benign or malignant with interactive graphs and AI.</p>", unsafe_allow_html=True)

# -----------------------------
# Load Dataset
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data.csv")  # Replace with your dataset
    return df

df = load_data()

# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.header("🔧 Input Tumor Features")
def user_input_features():
    clump_thickness = st.sidebar.slider('Clump Thickness', 1, 10, 5)
    cell_size = st.sidebar.slider('Uniformity of Cell Size', 1, 10, 5)
    cell_shape = st.sidebar.slider('Uniformity of Cell Shape', 1, 10, 5)
    marginal_adhesion = st.sidebar.slider('Marginal Adhesion', 1, 10, 5)
    single_epithelial = st.sidebar.slider('Single Epithelial Cell Size', 1, 10, 5)
    bare_nuclei = st.sidebar.slider('Bare Nuclei', 1, 10, 5)
    bland_chromatin = st.sidebar.slider('Bland Chromatin', 1, 10, 5)
    normal_nucleoli = st.sidebar.slider('Normal Nucleoli', 1, 10, 5)
    mitoses = st.sidebar.slider('Mitoses', 1, 10, 5)
    
    features = pd.DataFrame({
        'clump_thickness': [clump_thickness],
        'cell_size': [cell_size],
        'cell_shape': [cell_shape],
        'marginal_adhesion': [marginal_adhesion],
        'single_epithelial': [single_epithelial],
        'bare_nuclei': [bare_nuclei],
        'bland_chromatin': [bland_chromatin],
        'normal_nucleoli': [normal_nucleoli],
        'mitoses': [mitoses]
    })
    return features

input_df = user_input_features()

# -----------------------------
# Model Training
# -----------------------------
X = df.drop('diagnosis', axis=1)
y = df['diagnosis']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model = RandomForestClassifier()
model.fit(X_train, y_train)
prediction = model.predict(input_df)
prediction_proba = model.predict_proba(input_df)

# -----------------------------
# Tabs for Layout
# -----------------------------
tab1, tab2, tab3 = st.tabs(["🧪 Prediction", "📊 Graphs", "🎯 Model Info"])

# -----------------------------
# Tab 1 – Prediction
# -----------------------------
with tab1:
    st.subheader("Prediction Result")
    
    # Animated Progress Bar
    with st.spinner('Predicting...'):
        time.sleep(1)  # Simulate loading
    result = "Malignant ❌" if prediction[0] == 4 else "Benign ✅"
    color = "red" if prediction[0] == 4 else "green"
    
    st.markdown(f"<h2 style='color:{color}; text-align:center;'>{result}</h2>", unsafe_allow_html=True)
    
    st.subheader("Prediction Probability")
    proba_df = pd.DataFrame(prediction_proba, columns=['Benign', 'Malignant'])
    fig_proba = px.pie(proba_df.T, values=0, names=proba_df.columns, color=proba_df.columns,
                        color_discrete_map={'Benign':'green','Malignant':'red'}, title="Prediction Probability")
    st.plotly_chart(fig_proba, use_container_width=True)

# -----------------------------
# Tab 2 – Graphs
# -----------------------------
with tab2:
    st.subheader("Feature Distribution in Dataset")
    feature = st.selectbox("Select Feature to Visualize:", df.columns[:-1])
    fig_hist = px.histogram(df, x=feature, color='diagnosis', barmode='overlay',
                            labels={'diagnosis':'Tumor Type', feature:feature},
                            color_discrete_map={'2':'Benign', '4':'Malignant'},
                            title=f"{feature} Distribution by Tumor Type")
    st.plotly_chart(fig_hist, use_container_width=True)

    st.subheader("Feature Correlation Heatmap")
    corr = df.corr()
    fig, ax = plt.subplots(figsize=(10,6))
    sns.heatmap(corr, annot=True, cmap='coolwarm', ax=ax)
    st.pyplot(fig)

# -----------------------------
# Tab 3 – Model Info
# -----------------------------
with tab3:
    st.subheader("Model Performance Metrics")
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    st.info(f"Random Forest Accuracy: *{acc*100:.2f}%*")
    
    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    fig_cm, ax_cm = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Benign','Malignant'], yticklabels=['Benign','Malignant'], ax=ax_cm)
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("Actual")
    st.pyplot(fig_cm)

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.markdown("<p style='text-align:center;'>Developed for <b>Mathematics & AI Expo</b> by Sowmiya Sowmiya 💖</p>", unsafe_allow_html=True)