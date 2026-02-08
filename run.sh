#!/bin/bash

# Quick start script for Open Source RAG Application

echo "🚀 Starting Open Source RAG Application..."
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed. Please install Python 3.8 or higher."
    exit 1
fi

# Check if PyTorch is available (for transformers)
echo "🔍 Checking PyTorch installation..."
python3 -c "import torch" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "⚠️  PyTorch not found. It will be installed with requirements.txt"
fi

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "📥 Installing dependencies..."
pip install -q -r requirements.txt

# Note about model download
echo ""
echo "ℹ️  Note: On first run, the LLM model will be downloaded from Hugging Face"
echo "    This may take a few minutes depending on your internet connection."
echo ""

echo ""
echo "🎉 Setup complete!"
echo ""
echo "Starting Streamlit application..."
echo ""

# Run the application
streamlit run app.py

