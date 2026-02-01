import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

def train_delivery_model(file_path):
    df = pd.read_csv(file_path)
    features = ['Weather', 'Traffic', 'Vehicle']
    target = 'Delivery_Time'
    
    # CRITICAL FIX: Strip spaces from all string columns
    for col in features:
        df[col] = df[col].astype(str).str.strip()
    
    df_clean = df[features + [target]].dropna().copy()
    
    encoders = {}
    for col in features:
        le = LabelEncoder()
        df_clean[col] = le.fit_transform(df_clean[col])
        encoders[col] = le
        
    X = df_clean[features]
    y = df_clean[target]
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    print(f"✅ AI Model trained on {len(df_clean)} records (Spaces stripped!)")
    return model, encoders, features

if __name__ == "__main__":
    train_delivery_model('amazon_delivery.csv')