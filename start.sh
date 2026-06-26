#!/usr/bin/env bash
# Quick start script for RAG PDF System

set -e

echo "🚀 RAG PDF System - Quick Start"
echo "================================"

# Check Python version
python_version=$(python --version 2>&1 | cut -d' ' -f2)
echo "Python: $python_version"

# Check if .env exists
if [ ! -f .env ]; then
    echo ""
    echo "⚠️  No .env file found. Create one with your Gemini API key:"
    echo "    echo \"GEMINI_API_KEY=your_key_here\" > .env"
    echo ""
    echo "Get a key from: https://makersuite.google.com/app/apikey"
    exit 1
fi

# Install dependencies
echo ""
echo "📦 Installing dependencies..."
pip install -q -r requirements/base.txt

# Check if streamlit is available for UI
if command -v streamlit &> /dev/null; then
    echo ""
    echo "✅ Starting Streamlit UI..."
    echo "   Open http://localhost:8501 in your browser"
    streamlit run ui/app.py
else
    echo ""
    echo "📝 Starting FastAPI server..."
    echo "   API docs: http://localhost:8000/docs"
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
fi
