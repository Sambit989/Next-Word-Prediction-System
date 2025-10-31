# Custom Text Autocomplete and Suggestion System

An intelligent text prediction system built with Python, NLTK, and Streamlit that provides real-time word suggestions based on context. The system supports both file-based training (PDF/HTML) and direct text input.

## Features

- **Multiple Input Methods**
  - PDF file upload and text extraction
  - HTML file upload and parsing
  - Direct text input for training

- **Advanced Language Model**
  - N-gram based prediction (configurable N-gram size: 2-5)
  - Context-aware suggestions
  - Probability-based ranking of suggestions

- **Interactive UI Features**
  - Configurable suggestion count (1-10 suggestions)
  - Adjustable suggestion delay for better visibility
  - Progress indicators for all operations
  - Clickable suggestions that auto-complete your text

- **Model Management**
  - Save trained models for future use
  - Load previously saved models
  - Model persistence across sessions

## Requirements

```bash
streamlit
nltk
PyMuPDF (fitz)
beautifulsoup4
pandas
streamlit-lottie (optional)
```

## Installation

1. Clone the repository or download the source code
2. Install the required packages:
   ```bash
   pip install streamlit nltk PyMuPDF beautifulsoup4 pandas streamlit-lottie
   ```
3. Download required NLTK resources:
   ```python
   python -c "import nltk; nltk.download('punkt')"
   ```

## Usage

1. Start the application:
   ```bash
   streamlit run "custom text autocomplete and suggestion system.py"
   ```

2. Choose your input method:
   - **Upload File**: Support for PDF and HTML files
   - **Direct Text Input**: Paste or type text directly

3. Train the model:
   - Click "Extract Text" for uploaded files or "Use This Text" for direct input
   - Click "Train Model" to build the language model

4. Configure settings in the sidebar:
   - Adjust N-gram size (2-5)
   - Set number of suggestions (1-10)
   - Adjust suggestion delay (0-1 seconds)

5. Use the prediction:
   - Type text in the prediction input box
   - Click on suggestions to auto-complete
   - Save the model for future use

## Features in Detail

### Text Processing
- PDF text extraction with PyMuPDF
- HTML parsing with BeautifulSoup4
- Automatic text cleaning and normalization

### Language Model
- N-gram based prediction system
- Conditional Frequency Distribution
- Probability-based suggestion ranking

### User Interface
- Streamlit-based interactive web interface
- Real-time suggestion updates
- Progress indicators and animations
- Configurable settings

### Model Management
- Save/Load functionality for trained models
- Model persistence using pickle
- Named model management system

## Configuration Options

| Setting | Range | Description |
|---------|-------|-------------|
| N-gram Size | 2-5 | Number of words used for context |
| Suggestions | 1-10 | Number of suggestions to show |
| Delay | 0-1s | Time between showing suggestions |

## Best Practices

1. **Training Data**
   - Use high-quality text data
   - Provide sufficient training data
   - Use domain-specific text for better suggestions

2. **N-gram Size**
   - Larger values (4-5) for more accurate predictions
   - Smaller values (2-3) for general suggestions
   - Requires more training data for larger N-gram sizes

3. **Model Management**
   - Save models after significant training
   - Use meaningful names for saved models
   - Keep separate models for different domains

## Limitations

- Requires sufficient training data for accurate predictions
- Memory usage increases with larger N-gram sizes
- Processing time increases with larger input texts

## Contributing

Feel free to submit issues and enhancement requests!

## License

This project is licensed under the MIT License - see the LICENSE file for details.# Next-Word-Prediction-System
