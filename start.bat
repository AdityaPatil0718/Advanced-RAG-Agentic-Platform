@echo off
REM Quick start script for RAG PDF System (Windows)

echo 🚀 RAG PDF System - Quick Start
echo ================================

REM Check Python version
python --version

REM Check if .env exists
if not exist .env (
    echo.
    echo ⚠️  No .env file found. Create one with your Gemini API key:
    echo    echo GEMINI_API_KEY=your_key_here ^> .env
    echo.
    echo Get a key from: https://makersuite.google.com/app/apikey
    pause
    exit /b 1
)

REM Install dependencies
echo.
echo 📦 Installing dependencies...
pip install -q -r requirements/base.txt

REM Start Streamlit UI
echo.
echo ✅ Starting Streamlit UI...
echo    Open http://localhost:8501 in your browser
streamlit run ui/app.py
