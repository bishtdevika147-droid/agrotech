@echo off
REM ---------------------------------------------------------------------------
REM AgroTech Precision Diagnostic Engine - launcher
REM ---------------------------------------------------------------------------
setlocal

echo.
echo  ============================================================
echo   AgroTech Precision Diagnostic Engine
echo  ============================================================
echo.

if not exist "models\model_bundle.joblib" (
    echo  [1/2] No trained model bundle found. Training now...
    echo        This builds the six-source master dataset and fits all
    echo        three model heads. It takes a couple of minutes.
    echo.
    python -m scripts.train
    if errorlevel 1 goto :error
) else (
    echo  [1/2] Trained model bundle found.
)

echo.
echo  [2/2] Starting the Streamlit dashboard...
echo        Open http://localhost:8501 in your browser.
echo        Press Ctrl+C in this window to stop.
echo.
python -m streamlit run app.py
goto :eof

:error
echo.
echo  Training failed. Review the output above, then re-run this script.
exit /b 1
