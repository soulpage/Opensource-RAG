# Open Source RAG Application

A powerful Retrieval-Augmented Generation (RAG) application built entirely with open-source technologies. This application allows you to upload documents, ask questions, and get AI-powered answers based on your document content.

## 🚀 Features

- **Document Processing**: Support for PDF, TXT, DOCX, and Markdown files
- **Vector Database**: ChromaDB for efficient similarity search
- **Open Source LLM**: Direct integration with Hugging Face Transformers for local LLM inference
- **Modern UI**: Beautiful Streamlit-based web interface
- **RAG Pipeline**: Complete retrieval-augmented generation workflow
- **Easy Setup**: Simple installation and configuration
- **No API Required**: Everything runs locally on your machine

## 📋 Prerequisites

- Python 3.8 or higher
- 4GB+ RAM (8GB+ recommended for larger models)
- Optional: CUDA-enabled GPU for faster inference

## 🛠️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/soulpage/Opensource-RAG.git
cd Opensource-RAG
```

### 2. Install Python Dependencies

```bash
pip install -r requirements.txt
```

**Note:** The first time you run the application, it will automatically download the default model (google/flan-t5-base, ~250MB). This may take a few minutes depending on your internet connection.

## 🎯 Usage

### Quick Start (Recommended)

```bash
./run.sh
```

This script will:
- Create a virtual environment (if needed)
- Install all dependencies
- Load the LLM model (first run will download it)
- Start the Streamlit application

### Manual Start

Alternatively, you can start manually:

```bash
# Create virtual environment (first time only)
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start the application
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

### Using the Application

1. **Upload Documents**: Use the sidebar to upload PDF, TXT, DOCX, or MD files
2. **Or Paste Text**: Directly paste text content in the text area
3. **Ask Questions**: Type your questions in the chat interface
4. **View Sources**: Expand the sources section to see which documents were used

## 📁 Project Structure

```
opensource_rag/
├── app.py                 # Streamlit web application
├── rag_pipeline.py        # Main RAG orchestration
├── vector_store.py        # ChromaDB vector database management
├── llm_client.py          # Hugging Face Transformers LLM client
├── document_processor.py  # Document processing and chunking
├── config.py              # Configuration settings
├── requirements.txt       # Python dependencies
├── README.md              # This file
├── LICENSE                # MIT License
├── run.sh                 # Quick start script
└── .gitignore            # Git ignore rules
```

## ⚙️ Configuration

Edit `config.py` to customize:

- **Embedding Model**: Change `EMBEDDING_MODEL` (default: `all-MiniLM-L6-v2`)
- **LLM Model**: Change `LLM_MODEL` to use a different Hugging Face model
- **Chunk Size**: Adjust `CHUNK_SIZE` and `CHUNK_OVERLAP` for document chunking
- **Retrieval**: Modify `TOP_K_RESULTS` for number of retrieved documents
- **Generation**: Adjust `MAX_NEW_TOKENS` and `TEMPERATURE` for LLM responses

## 🔧 Environment Variables

```bash
# Optional: Set default LLM model (Hugging Face model name)
export LLM_MODEL=google/flan-t5-base
```

## 🧪 Supported Models

Any model from Hugging Face that supports text generation can be used. Popular lightweight options:

- `google/flan-t5-base` - Google's T5 model (default, ~250MB, good for CPU)
- `google/flan-t5-small` - Smaller version (~60MB, faster)
- `TinyLlama/TinyLlama-1.1B-Chat-v1` - Chat-optimized model (~600MB)
- `microsoft/phi-2` - Microsoft's Phi-2 model (~2.7GB, better quality)
- `gpt2` - OpenAI's GPT-2 (fallback, ~500MB)

**Note:** Larger models require more RAM/VRAM. Start with `google/flan-t5-base` for CPU usage.

## 📝 Example Workflow

1. Start the application: `streamlit run app.py`
2. Upload a PDF document about machine learning
3. Ask: "What are the main types of machine learning?"
4. The system will:
   - Search for relevant chunks in your document
   - Use the LLM to generate an answer based on the retrieved context
   - Show you the sources used

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- [Hugging Face](https://huggingface.co/) for providing open-source LLM models and transformers library
- [ChromaDB](https://www.trychroma.com/) for vector database capabilities
- [Streamlit](https://streamlit.io/) for the web framework
- [Sentence Transformers](https://www.sbert.net/) for embeddings

## 🐛 Troubleshooting

### Model Loading Error

If you see "LLM Model Not Loaded":
1. Check your internet connection (first run downloads the model)
2. Ensure you have enough disk space (models can be 250MB-3GB+)
3. Try a smaller model like `google/flan-t5-small` in `config.py`
4. Check console output for specific error messages

### Out of Memory Error

If you get memory errors:
1. Use a smaller model (e.g., `google/flan-t5-small` instead of `google/flan-t5-base`)
2. Reduce `MAX_NEW_TOKENS` in `config.py`
3. Close other applications to free up RAM
4. Consider using a GPU if available

### Import Errors

If you encounter import errors:
```bash
pip install --upgrade -r requirements.txt
```

### Vector Database Issues

If you need to reset the vector database, use the "Clear Database" button in the sidebar.

## 📚 Learn More

- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [ChromaDB Documentation](https://docs.trychroma.com/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [RAG Paper](https://arxiv.org/abs/2005.11401)
