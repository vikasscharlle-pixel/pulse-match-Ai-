from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from datetime import datetime

app = FastAPI(title="PulseMatch AI Engine", version="1.0.0")

# Allow React Frontend (Vite) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================
# 1. AI DONOR RANKING ENGINE
# ==========================================
COMPATIBILITY_MAP = {
    'O-': ['O-'],
    'O+': ['O-', 'O+'],
    'A-': ['O-', 'A-'],
    'A+': ['O-', 'O+', 'A-', 'A+'],
    'B-': ['O-', 'B-'],
    'B+': ['O-', 'O+', 'B-', 'B+'],
    'AB-': ['O-', 'A-', 'B-', 'AB-'],
    'AB+': ['O-', 'O+', 'A-', 'A+', 'B-', 'B+', 'AB-', 'AB+']
}

class DonorInput(BaseModel):
    id: str
    name: str
    blood_group: str
    phone: Optional[str] = ""
    lat: float
    lng: float
    last_donation_date: Optional[str] = None
    total_donations: int = 0
    total_requests: int = 0
    accepted_requests: int = 0

class RankRequest(BaseModel):
    hospital_lat: float
    hospital_lng: float
    required_blood_group: str
    donors: List[DonorInput]

def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2)**2
    return R * (2 * np.arcsin(np.sqrt(a)))

@app.post("/rank-donors")
def rank_donors(payload: RankRequest):
    if not payload.donors:
        return {"radius_used_km": 5, "matches": []}

    df = pd.DataFrame([d.model_dump() for d in payload.donors])

    # Hard Filter 1: 90-Day Eligibility Cooldown
    today = pd.Timestamp.now().normalize()
    df['last_donation_dt'] = pd.to_datetime(df['last_donation_date'], errors='coerce')
    df['days_since'] = (today - df['last_donation_dt']).dt.days
    df = df[(df['days_since'] >= 90) | (df['last_donation_dt'].isna())].copy()

    # Hard Filter 2: Blood Compatibility
    compatible = COMPATIBILITY_MAP.get(payload.required_blood_group, [])
    df = df[df['blood_group'].isin(compatible)].copy()

    if df.empty:
        return {"radius_used_km": 30, "matches": []}

    # Calculate Distance
    df['distance_km'] = haversine(
        payload.hospital_lat, payload.hospital_lng, df['lat'], df['lng']
    ).round(2)

    # Dynamic Search Radius Expansion (5km -> 15km -> 30km)
    radius_used = 5
    filtered_df = pd.DataFrame()
    for r in (5, 15, 30):

        candidate = df[df['distance_km'] <= r]
        if len(candidate) >= 2 or r == 30:
            filtered_df = candidate.copy()
            radius_used = r
            break

    if filtered_df.empty:
        return {"radius_used_km": radius_used, "matches": []}

    # Feature Scoring
    filtered_df['exact_match'] = np.where(
        filtered_df['blood_group'] == payload.required_blood_group, 1.0, 0.75
    )
    filtered_df['reliability'] = np.where(
        filtered_df['total_requests'] > 0,
        filtered_df['accepted_requests'] / filtered_df['total_requests'],
        0.6
    )

    scaler = MinMaxScaler()
    if len(filtered_df) > 1:
        filtered_df[['norm_dist', 'norm_hist']] = scaler.fit_transform(
            filtered_df[['distance_km', 'total_donations']]
        )
    else:
        filtered_df['norm_dist'] = 0.0
        filtered_df['norm_hist'] = 1.0

    filtered_df['proximity'] = 1.0 - filtered_df['norm_dist']

    # Weighted AI Score (0 - 100)
    filtered_df['ai_score'] = (
        (0.45 * filtered_df['proximity']) +
        (0.25 * filtered_df['reliability']) +
        (0.20 * filtered_df['exact_match']) +
        (0.10 * filtered_df['norm_hist'])
    ) * 100
    filtered_df['ai_score'] = filtered_df['ai_score'].round(1)

    ranked = filtered_df.sort_values(by='ai_score', ascending=False)
    results = ranked[['id', 'name', 'blood_group', 'phone', 'distance_km', 'ai_score']].to_dict(orient='records')
    return {"radius_used_km": radius_used, "matches": results}


# ==========================================
# 2. AI BLOOD SHORTAGE PREDICTION ENGINE
# ==========================================
BLOOD_MAP = {'O+': 0, 'O-': 1, 'A+': 2, 'A-': 3, 'B+': 4, 'B-': 5, 'AB+': 6, 'AB-': 7}

def train_shortage_model():
    np.random.seed(42)
    n = 300
    groups = np.random.choice(list(BLOOD_MAP.keys()), n)
    months = np.random.randint(1, 13, n)
    festival = np.random.choice([0, 1], n, p=[0.7, 0.3])
    outbreak = np.random.choice([0, 1], n, p=[0.8, 0.2])
    base_demand = np.random.randint(15, 35, n)
    # Realistic spike during festivals (travel accidents) & monsoon outbreaks
    demand = base_demand + (festival * 14) + (outbreak * 12) + np.random.randint(-3, 5, n)

    X = pd.DataFrame({
        'blood_code': [BLOOD_MAP[g] for g in groups],
        'month': months,
        'is_festival': festival,
        'is_outbreak': outbreak,
        'base_demand': base_demand
    })
    model = RandomForestRegressor(n_estimators=80, random_state=42)
    model.fit(X, demand)
    return model

shortage_model = train_shortage_model()

class InventoryItem(BaseModel):
    blood_group: str
    units: int

class ShortageRequest(BaseModel):
    inventory: List[InventoryItem]
    is_festival_season: bool = True
    is_outbreak_alert: bool = False

@app.post("/predict-shortage")
def predict_shortage(payload: ShortageRequest):
    current_month = datetime.now().month
    base_demands = {'O+': 34, 'O-': 28, 'A+': 26, 'A-': 18, 'B+': 30, 'B-': 16, 'AB+': 20, 'AB-': 15}

    predictions = []
    for item in payload.inventory:
        bg = item.blood_group
        X_in = pd.DataFrame([{
            'blood_code': BLOOD_MAP.get(bg, 0),
            'month': current_month,
            'is_festival': int(payload.is_festival_season),
            'is_outbreak': int(payload.is_outbreak_alert),
            'base_demand': base_demands.get(bg, 20)
        }])
        pred_demand = int(np.ceil(shortage_model.predict(X_in)[0]))
        deficit = max(0, pred_demand - item.units)

        if item.units < pred_demand * 0.5:
            risk = "High"
        elif item.units < pred_demand:
            risk = "Medium"
        else:
            risk = "Low"

        predictions.append({
            "blood_group": bg,
            "current_stock": item.units,
            "predicted_demand": pred_demand,
            "deficit": deficit,
            "risk_level": risk
        })

    return {
        "seasonal_factors": ["Holiday Travel Spike", "Monsoon Vector Trend"] if payload.is_outbreak_alert else ["Festival Travel Spike"],
        "predictions": predictions
    }

@app.get("/")
def health_check():
    return {"status": "PulseMatch AI Engine Online"}
