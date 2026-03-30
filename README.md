# 🚀 Genetic Rocket Lander: High-Fidelity Neuro-Evolutionary Control

![C++ Version](https://img.shields.io/badge/C%2B%2B-23-blue.svg)
![Docker](https://img.shields.io/badge/Docker-Ready-cyan.svg)
![Python](https://img.shields.io/badge/Python-3.10+-yellow.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Perfect%20Landing%20Achieved-brightgreen.svg)

**Genetic Rocket Lander** is an advanced autonomous flight simulator engineered in **C++23**. Instead of relying on traditional control theory (like PID or LQR), this project leverages **Neuro-Evolution** to train a spacecraft to navigate complex asteroid fields and perform a precision "Soft Landing" on the Moon. 

The system evolves its own control logic through natural selection. Starting with zero knowledge of physics, the AI autonomously learns to counteract gravity, manage fuel, utilize LiDAR sensors to dodge asteroids, and flawlessly land the rocket.

---

## 🛰️ Project Philosophy & Core Concept

The core challenge of this project is moving away from hard-coded heuristics. Through an **Evolutionary Strategy (ES)**, a massive population of rockets is subjected to a strict "survival of the fittest" regime.

Over hundreds of generations, the underlying **Neural Network** discovers optimal maneuvers. By shaping the fitness function around the *closest distance ever achieved* rather than just survival time, the AI is forced to break "Zero Gradient" plateaus and actively seek the landing pad, resulting in highly intelligent, biological-like learning.

---

## 🛠️ Technical Deep Dive

### 1. The Neural Network "Brain" (12-16-2 Topology)
Each rocket is powered by a custom feed-forward neural network acting as its flight computer:
* **Input Layer (12 Neurons):** * Relative Target Position ($\Delta x, \Delta y$).
  * Velocity Vector ($v_x, v_y$).
  * Current Rotation (Angle) and Angular Velocity.
  * **LiDAR Array:** 7 normalized raycasting distances detecting asteroids in real-time.
* **Hidden Layer (16 Neurons):** Utilizes `tanh` activation functions to map non-linear environmental relationships.
* **Output Layer (2 Neurons):** * `Main Thrust`: Real-time throttle control (0-100%) using a stable Sigmoid activation.
  * `Gimbal Angle`: Directional thrust vectoring for attitude control (using `tanh`).

### 2. Genetic Algorithm & Evolutionary Pipeline
The **GeneticManager** handles the generational transition for a population of 1,600 individuals:
* **Tournament Selection:** Evaluates parents using a tournament size of 5 to maintain high genetic diversity.
* **Mass Extinction (Reseed):** If the population stagnates for 20 generations, a catastrophic event wipes out 99% of the population, injecting fresh, randomized DNA to break out of local optima.
* **Multi-Scenario Evaluation:** Rockets are tested across multiple obstacle configurations (asteroid fields) simultaneously to ensure generalized navigation skills.

### 3. High-Precision Physics Engine (RK4)
To ensure simulation stability, the engine uses the **4th Order Runge-Kutta (RK4)** integration method. This prevents energy drift during high-thrust maneuvers.
* **Atmospheric Model:** Simulates lunar gravity and dynamic mass depletion (Fuel consumption).
* **Collision Detection:** Continuous intersection tests for asteroid radii and ground-level soft-landing conditions.

### 4. Cinematic Python Visualizer
The Pygame-based visualizer reads the exported `best_flight.json` telemetry. It features a dynamic auto-zooming camera, Earth-Moon distance scales, interactive LiDAR ray rendering, dynamic exhaust particles, and a fully textured lunar surface.

---

## 🚀 Getting Started & Prerequisites

To run this project seamlessly without worrying about C++ compiler conflicts or environmental setups, we rely on Docker for the heavy lifting and Python for rendering.

**Required Software:**
* **Docker Desktop** (Must be installed and running).
* **Python 3.12**
* **uv** (The Python package manager, required to execute the visualizer).

---

## 🕹️ How to Run the Simulation

The project is designed with a highly efficient dual-script workflow to save disk space and compilation time.

### 🔴 Option 1: Full Build & Train (`run.bat`)
**Use this when you have modified any C++ code (`.cpp` or `.h` files).**
* [cite_start]Executing `run.bat` will trigger `docker-compose up --build`[cite: 1]. 
* [cite_start]This tells Docker to completely recompile the C++ physics and genetic engine from scratch[cite: 1].
* [cite_start]Once the training is complete, the script automatically navigates into the `python-pygame` directory and runs `uv run visualizer.py` to show you the replay[cite: 1].

### 🟢 Option 2: Fast Train (`runNoBuild.bat`)
**Use this when you want the AI to attempt a new landing (new random seed) OR if you only modified the Python visualizer code.**
* [cite_start]Executing `runNoBuild.bat` triggers `docker-compose up` (starting in fast mode with no build step)[cite: 2].
* [cite_start]This skips the lengthy C++ recompilation entirely, instantly starting a new training session using the previously compiled engine[cite: 2]. 
* [cite_start]Upon completion, it automatically shows the replay via Pygame[cite: 3].

*Note: The Python visualizer controls are: `Space` (Pause/Play), `R` (Restart Replay), `Left/Right Arrows` (Step frames while paused), `Up/Down Arrows` (Adjust playback speed).*
