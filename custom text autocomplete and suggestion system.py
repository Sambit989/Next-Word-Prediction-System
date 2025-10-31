
import streamlit as st
import nltk
from nltk.util import ngrams
from nltk.tokenize import word_tokenize
from nltk.probability import ConditionalFreqDist
import fitz  # PyMuPDF
from bs4 import BeautifulSoup
import pandas as pd
import re

try:
    from streamlit_lottie import st_lottie
except Exception:
    st_lottie = None

import os
import pickle
import json
import requests
import time

# Ensure required NLTK tokenizers are available (punkt and punkt_tab)
for res, path in (('punkt', 'tokenizers/punkt'), ('punkt_tab', 'tokenizers/punkt_tab')):
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(res)


def load_pdf_as_html_text(file_path):
    """Load PDF and return page HTML concatenation."""
    doc = fitz.open(file_path)
    html_content = ""
    for page_num in range(doc.page_count):
        page = doc.load_page(page_num)
        html_content += page.get_text("html")
    return html_content


def extract_text_from_html(html_content):
    """Extract paragraphs and table cell text preserving sequence."""
    soup = BeautifulSoup(html_content, 'html.parser')
    text_sequence = []
    for element in soup.find_all(['p', 'table']):
        if element.name == 'p':
            text = element.get_text()
            text = re.sub(r'\s+', ' ', text)
            text_sequence.append(text.strip())
        elif element.name == 'table':
            for row in element.find_all('tr'):
                for cell in row.find_all(['td', 'th']):
                    cell_text = cell.get_text()
                    cell_text = re.sub(r'\s+', ' ', cell_text)
                    sentences = nltk.sent_tokenize(cell_text)
                    text_sequence.extend([s.strip() for s in sentences if s.strip()])
    return "\n".join(text_sequence)


def create_ngram_model(text, n=3):
    """Create ConditionalFreqDist for (n-1)-gram -> next-word frequencies."""
    words = word_tokenize(text.lower())
    if len(words) < n:
        n = max(2, len(words))
    n_grams = list(ngrams(words, n - 1))
    next_words = words[n - 1:]
    cfd = ConditionalFreqDist(zip(n_grams, next_words))
    return cfd


def generate_suggestions(cfd, text_seq, n=3, num_suggestions=10):
    words = word_tokenize(text_seq.lower())
    if len(words) < n - 1:
        return [f"Enter more context (at least {n-1} words)."]
    context = tuple(words[-(n - 1):])
    dist = cfd.get(context)
    if not dist:
        return ["No suggestions available for the given context."]
    # ConditionalFreqDist provides freqdist objects; get most common
    # Convert to FreqDist-like interface if necessary
    try:
        common = dist.most_common(num_suggestions)
    except Exception:
        # dist may be FreqDist; fallback
        common = sorted(dist.items(), key=lambda x: x[1], reverse=True)[:num_suggestions]
    suggestions = [w for w, _ in common]  # Return just the next word suggestions
    return suggestions


# Streamlit app
st.title('Custom Text Autocomplete and Suggestion System')

# Sidebar for configuration
with st.sidebar:
    st.header("Configuration")
    n_gram_size = st.slider("N-gram Size", min_value=2, max_value=5, value=3, 
                           help="Larger values consider more context but require more training data")
    suggestion_count = st.slider("Number of Suggestions", min_value=1, max_value=10, value=5)
    suggestion_delay = st.slider("Suggestion Delay (seconds)", min_value=0.0, max_value=1.0, value=0.3, step=0.1)
    
    # Model save/load section
    st.subheader("Model Management")
    model_name = st.text_input("Model Name", value="my_model")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button('Save Model'):
            if 'language_model' in st.session_state:
                with open(f"{model_name}.pkl", "wb") as f:
                    pickle.dump(st.session_state.language_model, f)
                st.success("Model saved!")
            else:
                st.warning("No trained model to save!")
                
    with col2:
        if st.button('Load Model'):
            try:
                with open(f"{model_name}.pkl", "rb") as f:
                    st.session_state.language_model = pickle.load(f)
                st.success("Model loaded!")
            except FileNotFoundError:
                st.error("No saved model found!")

# try showing a Lottie animation if available
try:
    lottie_coading = None
    lottie_coading = requests.get("https://lottie.host/4dcaaa11-51ca-437d-859a-a2a25f1db47d/3V8A4vLMNq.json", timeout=5).json()
except Exception:
    lottie_coading = None

if st_lottie and lottie_coading:
    try:
        st_lottie(lottie_coading, key="coading")
    except Exception:
        pass

# Input method selection
input_method = st.radio("Choose input method", 
                       ["Upload File", "Direct Text Input"],
                       horizontal=True)

if input_method == "Upload File":
    uploaded_file = st.file_uploader("Choose a PDF or HTML file", type=["pdf", "html"])

    if uploaded_file is not None:
        if uploaded_file.type == "application/pdf":
            # Save the uploaded PDF file temporarily
            with open("temp.pdf", "wb") as f:
                f.write(uploaded_file.getbuffer())

            if st.button('Extract Text from PDF'):
                with st.spinner('Extracting text from PDF...'):
                    # Load and preprocess data from the PDF file as HTML
                    html_content = load_pdf_as_html_text("temp.pdf")
                    text = extract_text_from_html(html_content)
                    st.session_state.text = text
                    st.session_state.word_count = len(text.split())
                    st.success('Text extracted successfully from PDF!')

        elif uploaded_file.type == "text/html":
            if st.button('Extract Text from HTML'):
                with st.spinner('Extracting text from HTML...'):
                    # Save the uploaded HTML file temporarily
                    html_content = uploaded_file.getvalue().decode("utf-8")
                    text = extract_text_from_html(html_content)
                    st.session_state.text = text
                    st.session_state.word_count = len(text.split())
                    st.success('Text extracted successfully from HTML!')
else:
    # Direct text input
    input_text = st.text_area("Enter or paste your training text here:", height=200)
    if st.button('Use This Text'):
        if input_text.strip():
            st.session_state.text = input_text
            st.session_state.word_count = len(input_text.split())
            st.success('Text saved and ready for training!')

if 'text' in st.session_state:
    # Display the extracted text
    st.subheader('Extracted Text:')
    st.text_area(label='Extracted Text', value=st.session_state.text, height=200)

    # Display the number of words in the extracted text
    st.write(f'Number of words in the extracted text: {st.session_state.word_count}')

    if st.button('Train Model'):
        text = st.session_state.text
        with st.spinner('Building language model...'):
            cfd = create_ngram_model(text)
            st.session_state.language_model = cfd
            st.success('Language model created and stored in session state')

# Prediction section
if 'language_model' in st.session_state:
    # Create columns for input and suggestions
    input_col, suggest_col = st.columns([2, 1])
    
    with input_col:
        text_seq = st.text_input("Enter text for prediction:", key="prediction_input")
        
    with suggest_col:
        st.markdown("### Suggestions")
        suggestion_placeholder = st.empty()
        
    if text_seq:
        with st.spinner('Generating suggestions...'):
            try:
                cfd = st.session_state.language_model
                words = word_tokenize(text_seq.lower())
                min_words = n_gram_size - 1
                
                if len(words) >= min_words:
                    context = tuple(words[-min_words:])
                    dist = cfd.get(context)
                    
                    if dist:
                        # Get the total frequency for normalization
                        total = sum(dist.values())
                        # Get suggestions with their probabilities
                        suggestions = sorted([(word, freq/total) 
                                           for word, freq in dist.items()], 
                                           key=lambda x: x[1], reverse=True)[:suggestion_count]
                        
                        # Create a progress bar
                        progress_bar = st.progress(0)
                        
                        # Create container for suggestions
                        with suggestion_placeholder.container():
                            st.markdown(f"#### Top {len(suggestions)} suggestions:")
                            
                            # Display suggestions with progress bar
                            for i, (word, prob) in enumerate(suggestions, 1):
                                prob_percent = prob * 100
                                progress_bar.progress(i / len(suggestions))
                                time.sleep(suggestion_delay)
                                
                                # Create clickable suggestion
                                if st.button(
                                    f"{word} ({prob_percent:.1f}%)",
                                    key=f"suggest_{i}",
                                    help=f"Click to append '{word}'"
                                ):
                                    # Update input with selected suggestion
                                    new_text = f"{text_seq} {word}".strip()
                                    st.session_state.prediction_input = new_text
                                    st.experimental_rerun()
                            
                        if suggestions:
                            st.balloons()
                    else:
                        suggestion_placeholder.info("No suggestions available for this context.")
                else:
                    suggestion_placeholder.info(f"Please enter at least {min_words} words for better suggestions.")
            except Exception as e:
                st.error(f"Prediction error: {e}")


