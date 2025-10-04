import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# Load model once
@st.cache_resource
def load_model():
    model_name = "Falconsai/text_summarization"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    summarizer = pipeline("summarization", model=model, tokenizer=tokenizer)
    return summarizer

summarizer = load_model()

# Streamlit UI
st.set_page_config(page_title="AI Text Summarizer", page_icon="🧠")
st.title("🧠 AI Text Summarizer")
st.write("Summarize long text or upload a .txt file using a Hugging Face Transformer model.")

# Input options
input_option = st.radio("Choose input method:", ["✍️ Write Text", "📂 Upload File"])

text_data = ""

if input_option == "✍️ Write Text":
    text_data = st.text_area("Enter your article or paragraph here:", height=200)
elif input_option == "📂 Upload File":
    uploaded_file = st.file_uploader("Upload a text file (.txt)", type=["txt"])
    if uploaded_file is not None:
        text_data = uploaded_file.read().decode("utf-8")

# Summarize button
if st.button("✨ Summarize"):
    if text_data.strip() == "":
        st.warning("⚠️ Please enter or upload some text first!")
    else:
        st.write("Generating summary... ⏳")
        summary = summarizer(text_data, max_length=130, min_length=30, do_sample=False)
        st.subheader("📝 Summary")
        st.success(summary[0]['summary_text'])
