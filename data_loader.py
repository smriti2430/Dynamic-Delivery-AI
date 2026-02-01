import pandas as pd
import numpy as np

def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371 
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi, dlambda = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlambda/2)**2
    return 2 * R * np.arctan2(np.sqrt(a), np.sqrt(1-a))

def prepare_data(file_path, return_coords=False):
    df = pd.read_csv(file_path)
    # We take the first 11 rows (1 warehouse + 10 customers)
    sample_df = df.head(11).copy() 
    
    locations = []
    # Node 0: Warehouse
    locations.append((sample_df.iloc[0]['Store_Latitude'], sample_df.iloc[0]['Store_Longitude']))
    
    # Nodes 1-10: Customers
    for i in range(1, len(sample_df)):
        locations.append((sample_df.iloc[i]['Drop_Latitude'], sample_df.iloc[i]['Drop_Longitude']))
    
    num_nodes = len(locations)
    dist_matrix = np.zeros((num_nodes, num_nodes))
    for i in range(num_nodes):
        for j in range(num_nodes):
            dist_matrix[i][j] = haversine_distance(locations[i][0], locations[i][1], 
                                                   locations[j][0], locations[j][1])
    
    # This is the part that was missing/broken!
    if return_coords:
        return dist_matrix, locations
    return dist_matrix, num_nodes