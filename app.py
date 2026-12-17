"""Streamlit web app.  Run:  streamlit run app.py"""
import joblib
import pandas as pd
import streamlit as st

from src.config import CLASSES, FEATURES, MODEL_PATH
from src.skill_gap import analyse

st.set_page_config(page_title="Placement Readiness", page_icon="🎓", layout="wide")


@st.cache_resource
def get_bundle():
    if not MODEL_PATH.exists():  # first run: build the data and model
        from src import data_generator, train
        data_generator.DATA_PATH.parent.mkdir(exist_ok=True)
        if not data_generator.DATA_PATH.exists():
            data_generator.generate().to_csv(data_generator.DATA_PATH, index=False)
        train.main()
    return joblib.load(MODEL_PATH)


st.title("🎓 Student Placement Readiness & Skill-Gap Prediction")
st.caption("Educational demo trained on synthetic data. Not a real placement guarantee.")
bundle = get_bundle()

with st.form("student"):
    student = {}
    groups = list(dict.fromkeys(v[4] for v in FEATURES.values()))
    for column, group in zip(st.columns(len(groups)), groups):
        column.subheader(group)
        for name, (label, low, high, default, g) in FEATURES.items():
            if g != group:
                continue
            step = 0.1 if isinstance(default, float) else 1
            student[name] = column.number_input(
                label, min_value=low, max_value=high, value=default, step=step)
    submitted = st.form_submit_button("Predict readiness", type="primary")

if submitted:
    result = analyse(student, bundle)
    st.header(f"Result: {result['prediction']}")
    for column, label in zip(st.columns(len(CLASSES)), CLASSES):
        column.metric(label, f"{result['probabilities'][label]:.1%}")

    st.subheader("Your skill gaps (highest priority first)")
    if not result["gaps"]:
        st.success("You meet every benchmark. Keep practising!")
    else:
        table = pd.DataFrame(result["gaps"])[["skill", "current", "target", "advice"]]
        table.index = range(1, len(table) + 1)
        st.table(table)
        st.bar_chart(pd.DataFrame(result["gaps"]).set_index("skill")["gap_pct"],
                     horizontal=True, x_label="Gap (% of the scale)")
    st.caption(f"Model: {bundle['name']}. Targets are the median values of "
               "students labelled 'Ready' in the training data.")
