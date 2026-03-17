import random
import joblib
import numpy as np
import pandas as pd
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime, timedelta

app = FastAPI(title="VoltIQ API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class DummyModel:
    def predict(self, X):
        return [random.uniform(70, 95)]
    def score_samples(self, X):
        return [-random.uniform(0.1, 0.9)]

class DummyScaler:
    def transform(self, X):
        return X

models_path = "./models/"
try:
    soh_model = joblib.load(os.path.join(models_path, "soh_model.pkl"))
    soh_scaler = joblib.load(os.path.join(models_path, "soh_scaler.pkl"))
    anomaly_model = joblib.load(os.path.join(models_path, "anomaly_model.pkl"))
    thermal_scaler = joblib.load(os.path.join(models_path, "thermal_scaler.pkl"))
    charging_model = joblib.load(os.path.join(models_path, "charging_model.pkl"))
    charging_scaler = joblib.load(os.path.join(models_path, "charging_scaler.pkl"))
    models_loaded = True
except Exception as e:
    print(f"Models not found, using dummy fallback: {e}")
    soh_model = DummyModel()
    soh_scaler = DummyScaler()
    anomaly_model = DummyModel()
    thermal_scaler = DummyScaler()
    charging_model = DummyModel()
    charging_scaler = DummyScaler()
    models_loaded = False

def clamp(val, min_val, max_val):
    return max(min_val, min(val, max_val))

class SoHInput(BaseModel):
    mean_voltage: float
    std_voltage: float
    mean_current: float
    mean_temp: float
    max_temp: float
    min_voltage: float
    voltage_range: float
    current_std: float
    cycle_duration: float

class ThermalInput(BaseModel):
    battery_voltage: float
    battery_current: float
    battery_temp: float
    max_battery_temp: float
    soc: float
    throttle: float
    acceleration: float
    ambient_temp: float

class ChargingInput(BaseModel):
    soc_start: float
    soc_target: float
    battery_cap_kwh: float
    charger_type: str

class EfficiencyInput(BaseModel):
    avg_power_kw: float
    duration_s: float
    avg_throttle: float
    regen_ratio_pct: float

class ResaleInput(BaseModel):
    soh_pct: float
    battery_capacity_kwh: float
    vehicle_age_years: float

class BattIQInput(BaseModel):
    soh_pct: float
    thermal_risk: float
    charge_hour: int

class DriverInput(BaseModel):
    avg_throttle: float
    avg_acceleration: float
    regen_ratio: float
    hard_brakes: float
    avg_speed: float

@app.post("/predict/soh")
def predict_soh(data: SoHInput):
    arr = np.array([[data.mean_voltage, data.std_voltage, data.mean_current, data.mean_temp, 
                     data.max_temp, data.min_voltage, data.voltage_range, data.current_std, data.cycle_duration]])
    try:
        scaled = soh_scaler.transform(arr)
        soh_pct = float(soh_model.predict(scaled)[0])
    except:
        soh_pct = 100 - (data.cycle_duration/1000) - (data.mean_temp - 25)*0.5
    
    soh_pct = clamp(soh_pct, 0.0, 100.0)
    
    if soh_pct >= 85: grade, label, color = "A", "Excellent", "green"
    elif soh_pct >= 70: grade, label, color = "B", "Good", "teal"
    elif soh_pct >= 55: grade, label, color = "C", "Fair", "amber"
    elif soh_pct >= 40: grade, label, color = "D", "Poor", "orange"
    else: grade, label, color = "F", "Critical", "red"
    
    rul_cycles = int(soh_pct * 12)
    battiq_score = int(soh_pct * 8.5)
    replace_now = bool(soh_pct < 40)
    
    return {
        "soh_pct": round(soh_pct, 2),
        "grade": grade,
        "label": label,
        "rul_cycles": rul_cycles,
        "battiq_score": battiq_score,
        "replace_now": replace_now,
        "color": color
    }

@app.post("/predict/thermal")
def predict_thermal(data: ThermalInput):
    temp_delta = data.max_battery_temp - data.battery_temp
    thermal_load = abs(data.battery_current) * data.battery_temp
    ambient_gap = data.battery_temp - data.ambient_temp
    power_draw = data.battery_voltage * abs(data.battery_current)
    
    arr = np.array([[data.battery_voltage, data.battery_current, data.battery_temp, data.max_battery_temp,
                     data.soc, data.throttle, data.acceleration, data.ambient_temp, temp_delta, thermal_load,
                     ambient_gap, power_draw]])
    try:
        scaled = thermal_scaler.transform(arr)
        score = anomaly_model.score_samples(scaled)[0]
        risk_score = clamp(abs(score)*100, 0, 100) if score < 0 else clamp(100 - score*10, 0, 100)
    except:
        risk_score = clamp((data.battery_temp - 25)*3 + abs(data.battery_current)*0.5, 0, 100)
    
    if risk_score > 70: risk_level, risk_color, is_anomaly = "HIGH", "red", True
    elif risk_score > 40: risk_level, risk_color, is_anomaly = "MEDIUM", "amber", False
    else: risk_level, risk_color, is_anomaly = "LOW", "green", False
    
    return {
        "risk_score": round(risk_score, 2),
        "risk_level": risk_level,
        "risk_color": risk_color,
        "is_anomaly": is_anomaly,
        "power_draw": round(power_draw, 2),
        "temp_delta": round(temp_delta, 2),
        "thermal_load": round(thermal_load, 2),
        "ambient_gap": round(ambient_gap, 2)
    }

@app.post("/predict/charging")
def predict_charging(data: ChargingInput):
    energy_needed = (data.soc_target - data.soc_start) / 100.0 * data.battery_cap_kwh
    out_schedule = []
    
    rates = {
        "DC Fast Charger": {"peak": 0.871, "offpeak": 1.135},
        "Level 1": {"peak": 2.254, "offpeak": 0.757},
        "Level 2": {"peak": 3.432, "offpeak": 0.765}
    }
    r = rates.get(data.charger_type, rates["Level 2"])
    
    best_cost = 9999
    best_hour = 0
    peak_cost = 0
    
    for h in range(24):
        is_offpeak = (h >= 22 or h <= 7)
        rate = r["offpeak"] if is_offpeak else r["peak"]
        cost = energy_needed * rate
        out_schedule.append({"hour": h, "cost": round(cost, 2), "is_offpeak": is_offpeak})
        if cost < best_cost:
            best_cost = cost
            best_hour = h
        if cost > peak_cost:
            peak_cost = cost
            
    savings_usd = peak_cost - best_cost
    savings_inr = savings_usd * 83
    
    return {
        "energy_needed_kwh": round(energy_needed, 2),
        "best_hour": best_hour,
        "best_cost_usd": round(best_cost, 2),
        "peak_cost_usd": round(peak_cost, 2),
        "savings_usd": round(savings_usd, 2),
        "savings_inr": round(savings_inr, 2),
        "schedule": out_schedule
    }

@app.post("/predict/efficiency")
def predict_efficiency(data: EfficiencyInput):
    est_energy_kwh = (data.avg_power_kw * data.duration_s) / 3600.0
    est_km = est_energy_kwh * 6.0
    co2_ev_kg = est_energy_kwh * 0.7
    co2_petrol_kg = est_km * 0.120
    co2_saved_kg = max(0.0, co2_petrol_kg - co2_ev_kg)
    carbon_credit_inr = co2_saved_kg * 1.5
    trees_equivalent = co2_saved_kg / 21.77
    
    score = 100.0 - (data.avg_throttle * 0.2) + (data.regen_ratio_pct * 0.5)
    
    return {
        "est_energy_kwh": round(est_energy_kwh, 2),
        "est_km": round(est_km, 2),
        "efficiency_score": round(clamp(score, 0, 100), 2),
        "co2_ev_kg": round(co2_ev_kg, 2),
        "co2_petrol_kg": round(co2_petrol_kg, 2),
        "co2_saved_kg": round(co2_saved_kg, 2),
        "carbon_credit_inr": round(carbon_credit_inr, 2),
        "trees_equivalent": round(trees_equivalent, 2)
    }

@app.post("/predict/resale")
def predict_resale(data: ResaleInput):
    new_cost = data.battery_capacity_kwh * 1200 * 83
    resale = new_cost * (data.soh_pct / 100.0) * 0.75
    value_retained_pct = (resale / new_cost) * 100 if new_cost > 0 else 0
    
    if data.soh_pct > 80: win = "Sell now for best value"
    elif data.soh_pct > 60: win = "Sell within 6 months"
    else: win = "Battery replacement may increase resale value"
    
    return {
        "resale_value_inr": round(resale, 2),
        "new_battery_cost_inr": round(new_cost, 2),
        "value_retained_pct": round(value_retained_pct, 2),
        "replacement_needed": data.soh_pct < 60,
        "best_sell_window": win
    }

@app.post("/predict/battiq")
def predict_battiq(data: BattIQInput):
    base = data.soh_pct * 8.5
    breakdown = []
    breakdown.append({"factor": "Base SoH", "impact": round(base,0), "direction": "positive"})
    
    t_impact = 0
    if data.thermal_risk > 70:
        t_impact = -50
    elif data.thermal_risk > 40:
        t_impact = -20
    if t_impact != 0:
        breakdown.append({"factor": "Thermal history", "impact": t_impact, "direction": "negative"})
        base += t_impact
        
    c_impact = 0
    if 8 <= data.charge_hour <= 22:
        c_impact = -15
        breakdown.append({"factor": "Charging behavior", "impact": c_impact, "direction": "negative"})
        base += c_impact
    else:
        breakdown.append({"factor": "Charging behavior", "impact": 10, "direction": "positive"})
        base += 10
        
    score = int(clamp(base, 0, 850))
    
    if score >= 700: grade, label, color = "A", "Excellent", "green"
    elif score >= 500: grade, label, color = "B", "Good", "teal"
    elif score >= 300: grade, label, color = "C", "Fair", "amber"
    else: grade, label, color = "D", "Poor", "red"
    
    return {
        "score": score,
        "grade": grade,
        "label": label,
        "color": color,
        "breakdown": breakdown
    }

@app.post("/predict/driver")
def predict_driver(data: DriverInput):
    score = 100.0
    score -= data.avg_throttle * 0.3
    score -= data.avg_acceleration * 5
    score += data.regen_ratio * 0.4
    score -= data.hard_brakes * 2
    score = clamp(score, 0, 100)
    battery_months_lost = (100 - score) * 0.15
    
    if score >= 80: label, color = "Eco Warrior", "green"
    elif score >= 60: label, color = "Good Driver", "teal"
    elif score >= 40: label, color = "Average", "amber"
    else: label, color = "Aggressive", "red"
    
    return {
        "score": round(score, 2),
        "label": label,
        "color": color,
        "battery_months_lost": round(battery_months_lost, 2),
        "radar_values": {
            "throttle": round(data.avg_throttle, 2),
            "regen": round(data.regen_ratio, 2),
            "braking": round(100 - data.hard_brakes*10, 2),
            "speed": round(data.avg_speed, 2),
            "acceleration": round(data.avg_acceleration, 2)
        }
    }

@app.get("/fleet/summary")
def get_fleet_summary():
    brands = ["Ather", "Ola", "TVS"]
    fleet = []
    for i in range(1, 21):
        soh = random.uniform(35, 98)
        risk = random.uniform(10, 90)
        
        if risk > 70: lvl, col = "HIGH", "red"
        elif risk > 40: lvl, col = "MEDIUM", "amber"
        else: lvl, col = "LOW", "green"
        
        fleet.append({
            "vehicle_id": f"TN-07-EV-{1000+i}",
            "brand": random.choice(brands),
            "model": "Pro",
            "soh_pct": round(soh, 2),
            "battiq_score": int(soh * 8.5) - (50 if risk > 70 else 0),
            "risk_level": lvl,
            "risk_color": col,
            "last_seen": f"{random.randint(1,60)}m ago",
            "efficiency_score": round(random.uniform(40, 95), 2),
            "co2_saved_kg": round(random.uniform(100, 5000), 2),
            "driver_score": round(random.uniform(50, 98), 2),
            "status": "Online" if random.random() > 0.1 else "Offline"
        })
    return fleet

@app.get("/fleet/vehicle/{vehicle_id}")
def get_vehicle_detail(vehicle_id: str):
    soh = random.uniform(35, 98)
    risk = random.uniform(10, 90)
    if risk > 70: lvl = "HIGH"
    elif risk > 40: lvl = "MEDIUM"
    else: lvl = "LOW"
    
    th_hist = [{"hour": h, "temp": round(random.uniform(25, 45), 2), "risk_score": round(random.uniform(10,90), 2)} for h in range(24)]
    soh_hist = [{"month": f"M{12-m}", "soh_pct": round(min(100, soh + m*0.5), 2)} for m in range(12)]
    trip_hist = [{"date": (datetime.now() - timedelta(days=d)).strftime("%Y-%m-%d"),
                  "distance_km": round(random.uniform(10, 80), 2),
                  "energy_kwh": round(random.uniform(0.5, 4.0), 2),
                  "efficiency_score": round(random.uniform(60, 95), 2),
                  "co2_saved_kg": round(random.uniform(1, 10), 2),
                  "avg_speed": round(random.uniform(20, 60), 2),
                  "regen_pct": round(random.uniform(10, 40), 2)} for d in range(10)]
    log = [{"date": (datetime.now() - timedelta(days=d*5)).strftime("%Y-%m-%d"),
            "event_type": random.choice(["Thermal Spike", "Deep Discharge", "Fast Charge Abuse", "Cell Imbalance", "Service Done"]),
            "severity": random.choice(["High", "Medium", "Low"]),
            "impact_on_soh": round(random.uniform(-1, 0), 2)} for d in range(5)]
            
    return {
        "vehicle_id": vehicle_id,
        "brand": random.choice(["Ather", "Ola", "TVS"]),
        "soh_pct": round(soh, 2),
        "battiq_score": int(soh * 8.5) - (50 if risk > 70 else 0),
        "risk_level": lvl,
        "thermal_history": th_hist,
        "soh_history": soh_hist,
        "trip_history": trip_hist,
        "incident_log": log,
        "passport": {
            "total_cycles": random.randint(100, 1000),
            "total_kwh_charged": round(random.uniform(300, 3000), 2),
            "worst_temp": round(random.uniform(40, 60), 2),
            "total_co2_saved": round(random.uniform(500, 5000), 2),
            "service_count": random.randint(0, 5)
        }
    }

@app.get("/fleet/anomalies")
def get_fleet_anomalies():
    out = []
    for i in range(15):
        risk = random.uniform(40, 95)
        if risk > 70: sev = "critical"
        else: sev = "warning"
        out.append({
            "id": f"EVT-{1000+i}",
            "timestamp": (datetime.now() - timedelta(minutes=random.randint(1,120))).strftime("%H:%M"),
            "vehicle_id": f"TN-07-EV-{1000+random.randint(1,20)}",
            "brand": random.choice(["Ather", "Ola", "TVS"]),
            "risk_score": round(risk, 2),
            "alert_type": random.choice(["Thermal Spike", "SoH Drop", "Deep Discharge", "Charging Abuse", "Cell Imbalance"]),
            "battery_temp": round(random.uniform(35, 55), 2),
            "power_draw": round(random.uniform(1000, 5000), 2),
            "ai_summary": "Detected unexpected behavior in battery pack.",
            "severity": sev
        })
    return out

@app.get("/service/tickets")
def get_service_tickets():
    out = []
    for i in range(10):
        out.append({
            "ticket_id": f"VQ-{10000+i}",
            "vehicle_id": f"TN-07-EV-{1000+random.randint(1,20)}",
            "brand": random.choice(["Ather", "Ola", "TVS"]),
            "issue_type": random.choice(["Battery Check", "Thermal Service", "Cell Replacement", "Full Diagnostic", "Routine"]),
            "status": random.choice(["Pending", "In Progress", "Resolved"]),
            "created_at": (datetime.now() - timedelta(days=random.randint(0,5))).strftime("%Y-%m-%d"),
            "assigned_to": random.choice(["Mechanic A", "Mechanic B", "Unassigned"]),
            "ml_diagnosis": "System recommended cell balancing.",
            "soh_at_time": round(random.uniform(40, 90), 2)
        })
    return out

@app.get("/admin/stats")
def get_admin_stats():
    return {
        "total_users": 150,
        "total_vehicles": 1200,
        "total_predictions": 45000,
        "uptime_pct": 99.9,
        "avg_response_ms": 24,
        "model_accuracy": 0.95,
        "alerts_today": 12,
        "co2_saved_total_kg": 25000.5
    }

@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": models_loaded,
        "version": "1.0.0"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
