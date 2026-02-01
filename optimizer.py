from pulp import *
from data_loader import prepare_data

# 1. Setup Data
dist_matrix, n = prepare_data('amazon_delivery.csv')
num_agents = 2  # Let's say we have 2 Swiggy/Amazon riders

# 2. Define Problem
prob = LpProblem("Delivery_Optimization", LpMinimize)

# 3. Decision Variables
# x[i][j] = 1 if agent travels from node i to j
x = LpVariable.dicts("Route", (range(n), range(n)), cat='Binary')

# 4. Objective Function: Minimize total distance
prob += lpSum([dist_matrix[i][j] * x[i][j] for i in range(n) for j in range(n)])

# 5. Constraints
# Each customer is visited exactly once
for j in range(1, n):
    prob += lpSum([x[i][j] for i in range(n) if i != j]) == 1

# Each customer is left exactly once
for i in range(1, n):
    prob += lpSum([x[i][j] for j in range(n) if i != j]) == 1

# Warehouse (Node 0) constraints
prob += lpSum([x[0][j] for j in range(1, n)]) == num_agents # Riders leave warehouse
prob += lpSum([x[i][0] for i in range(1, n)]) == num_agents # Riders return to warehouse

# 6. Solve
prob.solve()

print(f"Status: {LpStatus[prob.status]}")
if LpStatus[prob.status] == 'Optimal':
    print(f"Minimum Distance: {value(prob.objective):.2f} KM")