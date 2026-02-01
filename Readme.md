# Dynamic Delivery AI: Last-Mile Optimization 🚀

An end-to-end Operations Research (OR) and Machine Learning (ML) system designed to optimize quick-commerce delivery routes (Zepto/Blinkit style) using real-world Amazon logistics data.

### 🧠 Features
* **Predictive AI:** Random Forest Regressor trained on 43k+ records to predict travel time based on Weather and Traffic.
* **Optimization Engine:** Mixed-Integer Linear Programming (MILP) using PuLP to solve the Capacitated Vehicle Routing Problem (CVRP).
* **Robustness:** Handles real-world data inconsistencies (trailing spaces, casing) automatically.

### 🛠 Tech Stack
* **Language:** Python 3.13 (Mac optimized)
* **OR Solver:** COIN-OR Branch-and-Cut (CBC) via PuLP
* **ML Library:** Scikit-Learn (Random Forest)
* **Data Handling:** Pandas, NumPy