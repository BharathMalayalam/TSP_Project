# Project Report: TSP Optimizer
## Comparative Analysis of Hill Climbing and Simulated Annealing

### 1. Executive Summary
This project provides a comprehensive environment for solving the **Travelling Salesman Problem (TSP)** using two fundamental optimization techniques: **Hill Climbing (HC)** and **Simulated Annealing (SA)**. It includes a robust Python-based analytical core and a modern, high-performance web-based visualization dashboard for real-time comparative study.

---

### 2. Problem Statement: The Travelling Salesman Problem
The TSP is a classic combinatorial optimization problem. Given a list of cities and the distances between each pair of cities, the goal is to find the shortest possible route that visits each city exactly once and returns to the origin city. 

As an **NP-hard** problem, finding the global optimum for a large number of cities is computationally expensive, necessitating the use of heuristic and metaheuristic algorithms like HC and SA.

---

### 3. Core Algorithms

#### A. Hill Climbing (Greedy Local Search)
*   **How it works**: It starts with a random tour and iteratively explores the neighborhood by performing "swaps" (specifically **2-opt swaps**).
*   **Acceptance Criterion**: A new tour is accepted **only if** it is shorter than the current tour.
*   **Strength**: Extremely fast convergence.
*   **Weakness**: Highly susceptible to getting stuck in **local optima** (sub-optimal solutions that are better than their immediate neighbors but worse than the global best).

#### B. Simulated Annealing (Stochastic Metaheuristic)
*   **How it works**: Inspired by the annealing process in metallurgy. It starts at a high "temperature" where it can accept worse solutions to explore the search space. As the temperature "cools" down, it becomes more selective.
*   **Acceptance Criterion**: 
    1.  Better solutions are always accepted.
    2.  Worse solutions are accepted with a probability: $P = e^{-\Delta E / T}$ (where $\Delta E$ is the increase in distance and $T$ is the current temperature).
*   **Strength**: Ability to "jump out" of local optima.
*   **Weakness**: Requires careful tuning of parameters (Initial Temp, Cooling Rate).

---

### 4. Module Breakdown

#### I. Backend Core (Python)
Located in the `src/` directory, these modules handle heavy computations and batch processing.

| Module | Description | Key Components |
| :--- | :--- | :--- |
| `tsp_solver.py` | Core algorithm implementation. | `hill_climbing()`, `simulated_annealing()`, `two_opt_swap()` |
| `visualizations.py`| Static plotting and analysis. | Route plotting, convergence curves using Matplotlib/Plotly. |
| `ml_integration.py`| Future-proofing for ML-based solvers. | Integration hooks for neural-network-based path optimization. |

#### II. Web Frontend (Interactive Dashboard)
Located in the `frontend/` directory, providing a premium real-time visualization experience.

| File | Role | Technologies |
| :--- | :--- | :--- |
| `index.html` | Structure & Layout | HTML5, Google Fonts, Chart.js Library |
| `style.css` | Aesthetic Design | CSS3 (Glassmorphism, Neon Accents, Flex/Grid Layouts) |
| `app.js` | Logic & Interaction | Vanilla JavaScript, Canvas API |

---

### 5. Technical Stack & Dependencies

*   **Python Stack**:
    *   `NumPy`: Used for efficient coordinate manipulation and distance calculations.
    *   `Matplotlib`: For generating static comparison reports.
*   **Frontend Stack**:
    *   **Canvas API**: Used to draw glowing, high-performance route visualizations.
    *   **Chart.js**: Provides the dynamic line chart that tracks the convergence history of both algorithms.
    *   **Inter Font**: Modern typography for a premium workstation feel.

---

### 6. Workflow: How it Works

1.  **Initialization**: 
    *   The user specifies the number of cities.
    *   The system generates random 2D coordinates for each city.
    *   An initial "random tour" is established as a baseline.
2.  **Simulation Loop**:
    *   Both algorithms run in parallel steps.
    *   **Hill Climbing** constantly searches for a nearby improvement.
    *   **Simulated Annealing** explores broadly, accepting occasional detours to eventually find a superior global path.
3.  **Real-time Feedback**:
    *   The **Canvas** updates every few iterations to show the current best path.
    *   The **Chart** plots the "Distance vs Iteration" graph, showing how SA eventually overtakes HC in solution quality.
    *   **Stats Board** displays the current "Temperature" (SA) and "Total Distance".

---

### 7. Conclusion
This project demonstrates the trade-off between greedy convergence and stochastic exploration. While Hill Climbing is effective for simple problems, the Simulated Annealing implementation showcases superior resilience against local minima, making it a powerful tool for complex optimization tasks.
