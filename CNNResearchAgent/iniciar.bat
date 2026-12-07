
@echo off
title CNN Research Agent - AI Edition
color 0B

cd /d "%~dp0"

cls

echo ==========================================
echo    CNN RESEARCH AGENT v0.3 - AI EDITION
echo ==========================================
echo.
echo Python + Streamlit + OpenAI
echo.

where python >nul 2>&1

if errorlevel 1 (
    echo ERRO: Python nao encontrado.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Criando ambiente virtual...
    python -m venv .venv
    if errorlevel 1 goto erro
)

echo Verificando dependencias...

".venv\Scripts\python.exe" -c "import streamlit, pandas, pypdf, openai, dotenv" >nul 2>&1

if errorlevel 1 (
    echo Instalando dependencias...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto erro
)

if not exist ".env" (
    echo AVISO: Arquivo .env nao encontrado.
    echo A chave pode ser configurada pela interface.
)

echo.
echo Iniciando agente inteligente...
echo.
echo http://localhost:8501
echo.

".venv\Scripts\python.exe" -m streamlit run app.py --server.address localhost --server.port 8501 --theme.base dark --theme.primaryColor "#22d3ee" --theme.backgroundColor "#0b1120" --theme.secondaryBackgroundColor "#111827" --theme.textColor "#e2e8f0"

pause
exit /b 0

:erro
echo.
echo Erro durante a inicializacao.
pause
exit /b 1
