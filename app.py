
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = "./spam_model"

st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📱",
    layout="centered"
)


@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH
    )

    model.eval()

    return tokenizer, model


tokenizer, model = load_model()


def predict_sms(message):

    inputs = tokenizer(
        message,
        return_tensors="pt",
        truncation=True,
        max_length=128
    )

    with torch.no_grad():

        outputs = model(**inputs)

    probabilities = torch.softmax(
        outputs.logits,
        dim=-1
    )

    prediction = torch.argmax(
        probabilities,
        dim=-1
    ).item()

    confidence = probabilities[
        0,
        prediction
    ].item()

    label = model.config.id2label[
        prediction
    ]

    return label, confidence


st.title("📱 SMS Spam Detector")

st.write(
    "Enter an SMS message and the "
    "DistilBERT Transformer will classify it."
)

message = st.text_area(
    "Enter your message:",
    height=180
)


if st.button("🔍 Analyze Message"):

    if not message.strip():

        st.warning(
            "Please enter a message."
        )

    else:

        with st.spinner("Analyzing..."):

            label, confidence = predict_sms(
                message
            )

        st.subheader("Result")

        if label == "SPAM":

            st.error("🚨 SPAM")

        else:

            st.success("✅ HAM / NOT SPAM")

        st.metric(
            "Confidence",
            f"{confidence * 100:.2f}%"
        )
