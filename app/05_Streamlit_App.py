import streamlit as st
import pandas as pd
from transformers import BertTokenizer, BertForSequenceClassification, pipeline

# -----------------------------------
# PAGE CONFIG
# -----------------------------------
st.set_page_config(
    page_title="Cognitive Workload Assessment",
    page_icon="🧠",
    layout="wide"
)

# -----------------------------------
# LOAD MODEL
# -----------------------------------
@st.cache_resource
def load_model():

    tokenizer = BertTokenizer.from_pretrained(
        "bert-base-uncased"
    )

    model = BertForSequenceClassification.from_pretrained(
        "../notebooks/results/checkpoint-3200"
    )

    classifier = pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        top_k=None      # IMPORTANT
    )

    return classifier


classifier = load_model()

# -----------------------------------
# LABEL MAP
# -----------------------------------
label_map = {
    "LABEL_0": "High Workload",
    "LABEL_1": "Low Workload",
    "LABEL_2": "Medium Workload"
}

# -----------------------------------
# SESSION STATE
# -----------------------------------
if "history" not in st.session_state:
    st.session_state.history = []

# -----------------------------------
# SIDEBAR
# -----------------------------------
st.sidebar.title("🧠 Cognitive Workload Assessment")

st.sidebar.markdown("## Workload Levels")

st.sidebar.markdown("🔴 High Workload")
st.sidebar.markdown("🟡 Medium Workload")
st.sidebar.markdown("🟢 Low Workload")

st.sidebar.markdown("---")

st.sidebar.info(
"""
Model: BERT-base-uncased

Accuracy: 96.84%

Classes:
- High
- Medium
- Low
"""
)

# -----------------------------------
# TITLE
# -----------------------------------
st.title("🧠 Cognitive Workload Assessment")

text = st.text_area(
    "Enter a sentence describing your condition"
)

col1, col2 = st.columns(2)

predict_button = col1.button("Predict")
clear_button = col2.button("Clear History")

if clear_button:
    st.session_state.history = []

# -----------------------------------
# PREDICTION
# -----------------------------------
if predict_button:

    if text.strip() == "":
        st.warning("Please enter a sentence.")

    else:

        with st.spinner("Analyzing..."):

            result = classifier(text)

            # flatten output
            result = result[0]

            # sort by probability
            result = sorted(
                result,
                key=lambda x: x["score"],
                reverse=True
            )

            best = result[0]

            workload = label_map[best["label"]]

            confidence = best["score"]

        # -------------------------
        # Prediction
        # -------------------------
        st.header("Prediction")

        if workload == "High Workload":
            st.error(f"🔴 {workload}")

        elif workload == "Medium Workload":
            st.warning(f"🟡 {workload}")

        else:
            st.success(f"🟢 {workload}")

        # -------------------------
        # Confidence
        # -------------------------
        st.header("Confidence")

        st.progress(float(confidence))

        st.write(
            f"{confidence:.2%}"
        )

        # -------------------------
        # Probabilities
        # -------------------------
        st.header("Class Probabilities")

        for item in result:

            label = label_map[item["label"]]

            score = item["score"]

            st.write(
                f"{label}: {score:.2%}"
            )

            st.progress(float(score))

        # -------------------------
        # Save history
        # -------------------------
        st.session_state.history.append(
            {
                "Sentence": text,
                "Prediction": workload,
                "Confidence (%)": round(
                    confidence * 100,
                    2
                )
            }
        )

# -----------------------------------
# HISTORY
# -----------------------------------
if len(st.session_state.history) > 0:

    st.header("Prediction History")

    df = pd.DataFrame(
        st.session_state.history
    )

    st.dataframe(
        df,
        use_container_width=True
    )