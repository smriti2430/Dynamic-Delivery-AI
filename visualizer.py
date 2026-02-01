import matplotlib.pyplot as plt

def plot_delivery_routes(locations, x_vars, n):
    plt.figure(figsize=(12, 8))
    
    # 1. Plot the Warehouse (Red Square)
    plt.plot(locations[0][1], locations[0][0], 'rs', markersize=15, label='Dark Store (Warehouse)')
    
    # 2. Plot Customers (Blue Circles)
    for i in range(1, n):
        plt.plot(locations[i][1], locations[i][0], 'bo', markersize=8)
        plt.text(locations[i][1], locations[i][0], f' Cust {i}', fontsize=12)

    # 3. Draw the Optimized Routes
    for i in range(n):
        for j in range(n):
            # If the solver chose this path (value is 1)
            if x_vars[i][j].varValue is not None and x_vars[i][j].varValue > 0.5:
                plt.annotate('', xy=(locations[j][1], locations[j][0]), 
                             xytext=(locations[i][1], locations[i][0]),
                             arrowprops=dict(arrowstyle='->', color='green', lw=2, mutation_scale=20))

    plt.title("Dynamic Delivery AI: Optimized Agent Pathing", fontsize=15)
    plt.xlabel("Longitude", fontsize=12)
    plt.ylabel("Latitude", fontsize=12)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()