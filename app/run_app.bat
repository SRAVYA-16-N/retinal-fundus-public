@echo off
rem Start the local glaucoma screening app (Windows). Double-click, or run from any folder.
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
  echo Project virtual environment not found at .venv - see app\README.md
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m app %*
pause
