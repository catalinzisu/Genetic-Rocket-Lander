@echo off
echo =========================================
echo 1. TRAINING (DOCKER)...
echo =========================================
docker-compose up --build

echo.
echo =========================================
echo 2. DONE! SHOWING REPLAY...
echo =========================================
cd python-pygame
uv run visualizer.py
cd ..