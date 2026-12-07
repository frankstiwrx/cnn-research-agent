
@echo off
title CNN Research Agent
color 0B

cd /d "%~dp0"

cls

echo ==========================================
echo         CNN RESEARCH AGENT v0.2
echo    Scientific Research Intelligence
echo ==========================================
echo.

where python >nul 2>&1

if errorlevel 1 (
    echo ERRO: Python nao encontrado.
    echo Instale o Python e adicione ao PATH.
    pause
    exit /b 1
)

if not exist "cnn_research_agent.py" (
    echo ERRO: Motor de pesquisa nao encontrado.
    pause
    exit /b 1
)

if not exist "app.py" (
    echo ERRO: Interface app.py nao encontrada.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Criando ambiente virtual...
    python -m venv .venv
    if errorlevel 1 goto erro
)

echo Verificando dependencias...

".venv\Scripts\python.exe" -c "import streamlit, pandas, pypdf" >nul 2>&1

if errorlevel 1 (
    echo Instalando dependencias...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto erro
)

echo.
echo Iniciando CNN Research Agent...
echo.
echo Endereco: http://localhost:8501
echo Para encerrar, pressione CTRL+C.
echo.

".venv\Scripts\python.exe" -m streamlit run app.py --server.address localhost --server.port 8501 --theme.base dark --theme.primaryColor "#22d3ee" --theme.backgroundColor "#0b1120" --theme.secondaryBackgroundColor "#111827" --theme.textColor "#e2e8f0"

pause
exit /b 0

:erro
echo.
echo Ocorreu um erro durante a inicializacao.
pause
exit /b 1
