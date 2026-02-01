import pandas as pd
import numpy as np
from pulp import *
from predictor import train_delivery_model
from data_loader import prepare_data

# 1. Initialize AI and Load Data
print("🤖 AI is analyzing historical deliveries...")
ai_model, encoders, feat_cols = train_delivery_model('amazon_delivery.csv')

print("📍 Loading delivery coordinates...")
dist_matrix, n = prepare_data('amazon_delivery.csv')

# --- NEW ROBUST LABEL PICKER ---
# This looks at what the AI actually learned and picks a valid label
def get_valid_label(col_name, preferred):
    valid_options = [str(c) for c in encoders[col_name].classes_]
    # Check if our preferred word is in the list (ignoring case and spaces)
    for option in valid_options:
        if preferred.lower().strip() == option.lower().strip():
            return option
    # If not found, just pick the first available valid label
    return valid_options[0]

# Automatically pick valid labels from YOUR specific dataset
weather = get_valid_label('Weather', 'Sunny')
traffic = get_valid_label('Traffic', 'Low')
vehicle = get_valid_label('Vehicle', 'Motorcycle')

print(f"🔄 Using valid labels found in data: {weather}, {traffic}, {vehicle}")

# 2. Define Scenario
current_scenario = pd.DataFrame([[weather, traffic, vehicle]], columns=feat_cols)

# Encode the scenario
for col in feat_cols:
    current_scenario[col] = encoders[col].transform(current_scenario[col])

# 3. Predict & Optimize
predicted_base_time = ai_model.predict(current_scenario)[0]
print(f"✅ AI Prediction: These conditions take ~{predicted_base_time:.2f} mins on average.")

# Time-Weighted Matrix
time_matrix = dist_matrix * (predicted_base_time / 10) 

# OR Optimization
prob = LpProblem("AI_Dynamic_Delivery", LpMinimize)
nodes = range(n)
x = LpVariable.dicts("route", (nodes, nodes), cat='Binary')
u = LpVariable.dicts("u", range(1, n), lowBound=1, upBound=n-1, cat='Continuous')

prob += lpSum([time_matrix[i][j] * x[i][j] for i in nodes for j in nodes if i != j])

for j in range(1, n):
    prob += lpSum([x[i][j] for i in nodes if i != j]) == 1
for i in range(1, n):
    prob += lpSum([x[i][j] for j in nodes if i != j]) == 1

for i in range(1, n):
    for j in range(1, n):
        if i != j:
            prob += u[i] - u[j] + (n * x[i][j]) <= n - 1

prob.solve(PULP_CBC_CMD(msg=0))

print("\n--- OPTIMIZATION RESULTS ---")
print(f"Status: {LpStatus[prob.status]}")
print(f"Total AI-Optimized Time: {value(prob.objective):.2f} Minutes")

from visualizer import plot_delivery_routes

# Correctly call the updated data_loader
dist_matrix, locations_coords = prepare_data('amazon_delivery.csv', return_coords=True) 

print("🎨 Generating Route Map...")
plot_delivery_routes(locations_coords, x, n)