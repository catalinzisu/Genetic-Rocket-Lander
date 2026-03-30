@echo off
echo =========================================
echo 1. STARTING TRAINING (FAST MODE - NO BUILD)...
echo =========================================
docker-compose up

echo.
echo =========================================
echo 2. DONE! SHOWING REPLAY...
echo =========================================
cd python-pygame
uv run visualizer.py
cd ..