import streamlit as st
import pandas as pd
import joblib
from sklearn.datasets import load_wine
st.title("Classificação de vinhos")
st.caption("Projeto acadêmico: classes de cultivar, não qualidade do vinho.")
wine=load_wine(as_frame=True)
@st.cache_resource
def load_model():
    return joblib.load("modelo_vinho.joblib")
with st.form("wine"):
    values={}
    for col in wine.data.columns:
        values[col]=st.number_input(col, min_value=0.0, value=float(wine.data[col].median()), format="%.4f")
    submit=st.form_submit_button("Classificar")
if submit:
    model=load_model()
    pred=model.predict(pd.DataFrame([values],columns=wine.data.columns))[0]
    st.success(f"Classe prevista: {wine.target_names[pred]}")
