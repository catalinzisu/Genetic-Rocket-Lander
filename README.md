# 🚀 Genetic Rocket Lander: High-Fidelity Neuro-Evolutionary Control

![C++ Version](https://img.shields.io/badge/C%2B%2B-23-blue.svg)
![Docker](https://img.shields.io/badge/Docker-Ready-cyan.svg)
![Python](https://img.shields.io/badge/Python-3.10+-yellow.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Undergoing%20Optimization-orange.svg)

**Genetic Rocket Lander** is an advanced autonomous flight simulator engineered in **C++23**. Instead of relying on traditional control theory (like PID or LQR), this project leverages **Neuro-Evolution** to train a spacecraft to navigate complex environments and perform precision "Soft Landings." 

The system evolves its own control logic through natural selection, combining high-performance systems programming with artificial intelligence.

---

## 🛰️ Project Philosophy & Core Concept

The core challenge of this project is to move away from hard-coded heuristics. In this simulation, the rocket starts with zero knowledge of physics. Through an **Evolutionary Strategy (ES)**, the population is subjected to a "survival of the fittest" regime. 

Over hundreds of generations, the underlying **Neural Network** discovers optimal maneuvers to counteract gravity, manage fuel consumption, and avoid obstacles—mimicking biological evolution to solve a complex engineering problem.

---

## 🛠️ Technical Deep Dive

### 1. The Neural Network "Brain" (12-16-2 Topology)
Each rocket is powered by a feed-forward neural network that acts as its flight control computer.
* **Input Layer (12 Neurons):** * Relative Target Position ($\Delta x, \Delta y$).
    * Velocity Vector ($v_x, v_y$).
    * Current Rotation (Angle) and Angular Velocity.
    * **Lidar Array:** 7 normalized raycasting distances detecting asteroids.
* **Hidden Layer (16 Neurons):** Utilizes `tanh` activation functions to map non-linear environmental relationships.
* **Output Layer (2 Neurons):** * `Main Thrust`: Real-time throttle control (0-100%).
    * `Gimbal Angle`: Directional thrust vectoring for attitude control.

### 2. Genetic Algorithm & Evolutionary Pipeline
The **GeneticManager** handles the generational transition using a high-performance stochastic approach:
* **Fitness Function:** A multi-objective scoring system:
    $$Fitness = \frac{W_1}{Dist_{target} + 1} + (Fuel \times W_2) + \text{Landing\_Bonus} - \text{Crash\_Penalty}$$
* **Selection (Elitism):** The top 10% of the population (the "Elites") are cloned directly into the next generation.
* **Crossover:** Uniform crossover combines the weights of two successful parents to produce offspring with hybrid traits.
* **Mutation:** Gaussian noise is applied to synaptic weights at a rate of ~8%, allowing for the discovery of new flight maneuvers.

### 3. High-Precision Physics Engine (RK4)
To ensure simulation stability, the engine uses the **4th Order Runge-Kutta (RK4)** integration method. This is significantly more accurate than standard Euler integration, preventing energy drift during high-thrust maneuvers.
* **Atmospheric Model:** Constant gravity ($9.81 m/s^2$) and mass depletion logic (Fuel consumption).
* **Collision Detection:** Circle-to-circle intersection tests for asteroids and ground-level detection for landing success.

---

## 🏗️ Full-Stack Architecture

The project is architected as a decoupled system to maximize performance and flexibility:

1.  **Backend (C++23):** The "Heavy Lifter." Handles the genetic training, neural network inference, and the physics world.
2.  **Infrastructure (Docker):** A containerized environment ensures that the GCC 13 toolchain and CMake build system work out-of-the-box on any machine.
3.  **Data Layer (JSON):** High-fidelity flight data is serialized into JSON telemetry files.
4.  **Frontend (Python/Pygame):** A dedicated visualizer reads the telemetry to provide a smooth 60 FPS playback of the "Best Flight" from each training session.

---

## 🚀 Getting Started

### Prerequisites
* **Docker Desktop** (Recommended for Windows/Linux/Mac)
* **Python 3.10+** (For visualization)

### 1. Execute Training (C++)
Run the evolutionary loop inside the Docker container:
```bash
docker-compose up --build
