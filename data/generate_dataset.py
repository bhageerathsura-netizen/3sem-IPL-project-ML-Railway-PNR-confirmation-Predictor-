"""
Data generation script for Indian Railways PNR Berth Confirmation Prediction
Creates realistic historical booking trajectory datasets adhering to authentic IRCTC
patterns, quota dynamics, coach capacities, and cancellation velocity across major rail corridors.
"""

import os
import random
import numpy as np
import pandas as pd

np.random.seed(42)
random.seed(42)

TOTAL_SAMPLES = 20000

CORRIDORS = {
    "Delhi-Mumbai": {"base_cancellation_rate": 0.22, "demand_factor": 1.25, "trains": ["12952 Mumbai Rajdhani", "12954 August Kranti", "12926 Paschim SF"]},
    "Delhi-Kolkata": {"base_cancellation_rate": 0.20, "demand_factor": 1.30, "trains": ["12302 Howrah Rajdhani", "12314 Sealdah Rajdhani", "12382 Poorva SF"]},
    "Bangalore-Chennai": {"base_cancellation_rate": 0.26, "demand_factor": 1.10, "trains": ["20608 Vande Bharat", "12608 Lalbagh SF", "12028 Shatabdi"]},
    "Delhi-Chennai": {"base_cancellation_rate": 0.18, "demand_factor": 1.20, "trains": ["12434 Chennai Rajdhani", "12616 Grand Trunk SF", "12622 Tamil Nadu Express"]},
    "Mumbai-Goa": {"base_cancellation_rate": 0.24, "demand_factor": 1.15, "trains": ["22230 Vande Bharat", "10104 Mandovi Express", "12052 Jan Shatabdi"]},
    "Delhi-Bangalore": {"base_cancellation_rate": 0.19, "demand_factor": 1.28, "trains": ["22692 Bengaluru Rajdhani", "12628 Karnataka SF Express"]},
    "Bangalore-Hyderabad": {"base_cancellation_rate": 0.25, "demand_factor": 1.12, "trains": ["20704 Vande Bharat", "12786 Kacheguda SF"]},
    "Kolkata-Chennai": {"base_cancellation_rate": 0.21, "demand_factor": 1.18, "trains": ["12841 Coromandel Express", "12839 Howrah Chennai Mail"]}
}

# Real-world coach allocations per class on a standard 22-coach train
CLASS_CONFIG = {
    "1A": {"coaches": 1.0, "berths_per_coach": 22, "cancellation_propensity": 0.15, "max_wl": 15},
    "2A": {"coaches": 3.0, "berths_per_coach": 48, "cancellation_propensity": 0.20, "max_wl": 45},
    "3A": {"coaches": 8.0, "berths_per_coach": 72, "cancellation_propensity": 0.24, "max_wl": 90},
    "3E": {"coaches": 3.0, "berths_per_coach": 83, "cancellation_propensity": 0.22, "max_wl": 70},
    "SL": {"coaches": 10.0, "berths_per_coach": 80, "cancellation_propensity": 0.28, "max_wl": 150},
    "CC": {"coaches": 12.0, "berths_per_coach": 78, "cancellation_propensity": 0.22, "max_wl": 65}
}

# Quota allocation and clearing priority
QUOTAS = {
    "GNWL": {"efficiency": 1.00, "chart_prep_seats": 10.0, "weight": 0.65},
    "RLWL": {"efficiency": 0.35, "chart_prep_seats": 2.5, "weight": 0.22},
    "PQWL": {"efficiency": 0.22, "chart_prep_seats": 1.0, "weight": 0.13}
}

def generate_records():
    records = []
    corridor_names = list(CORRIDORS.keys())
    quota_names = list(QUOTAS.keys())
    quota_weights = [QUOTAS[q]["weight"] for q in quota_names]
    class_names = list(CLASS_CONFIG.keys())
    
    for i in range(TOTAL_SAMPLES):
        corridor = random.choice(corridor_names)
        corr_info = CORRIDORS[corridor]
        train = random.choice(corr_info["trains"])
        
        if "Rajdhani" in train or "Vande Bharat" in train or "Shatabdi" in train:
            category = "Rajdhani/VB"
        elif "Duronto" in train:
            category = "Duronto"
        elif "SF" in train or "Superfast" in train:
            category = "Superfast"
        else:
            category = "Express"
            
        coach_class = random.choices(
            class_names, 
            weights=[0.05, 0.15, 0.35, 0.10, 0.30, 0.05]
        )[0]
        
        if category == "Rajdhani/VB" and coach_class == "SL":
            coach_class = random.choice(["2A", "3A", "3E", "1A"])
        if category != "Rajdhani/VB" and coach_class == "CC" and "Jan Shatabdi" not in train:
            coach_class = "3A"
            
        quota = random.choices(quota_names, weights=quota_weights)[0]
        
        # Lead time in days: 1 to 120 days
        if random.random() < 0.40:
            lead_time_days = int(np.random.exponential(scale=6)) + 1
        else:
            lead_time_days = int(np.random.uniform(7, 75))
        lead_time_days = min(max(lead_time_days, 1), 120)
        
        cfg = CLASS_CONFIG[coach_class]
        q_info = QUOTAS[quota]
        
        # Waitlist rank: distributed between 1 and max_wl for class
        max_wl = cfg["max_wl"]
        if random.random() < 0.50:
            current_wl = int(np.random.exponential(scale=max_wl * 0.25)) + 1
        else:
            current_wl = int(np.random.uniform(1, max_wl))
        current_wl = min(max(current_wl, 1), max_wl)
        
        is_festive_season = 1 if random.random() < 0.20 else 0
        is_weekend = 1 if random.random() < 0.28 else 0
        
        # Total seats available on the train for this class
        total_class_seats = cfg["coaches"] * cfg["berths_per_coach"]
        base_rate = corr_info["base_cancellation_rate"] * cfg["cancellation_propensity"] * 4.0
        
        # Expected daily cancellations across this class
        daily_cancellations = (total_class_seats * base_rate) / 30.0
        if is_festive_season:
            daily_cancellations *= 0.35  # Cancellations plummet during festivals
        if is_weekend:
            daily_cancellations *= 0.72  # Lower cancellations on weekends
            
        # Expected cleared seats over remaining lead time
        # Sub-linear time scaling (more cancellations happen in the final 10 days)
        time_factor = (lead_time_days ** 0.88)
        expected_cleared = daily_cancellations * time_factor * q_info["efficiency"]
        
        # Unused Emergency/HO Quota released at Chart Prep (4 hours prior) + RAC Allocation
        chart_release = q_info["chart_prep_seats"] * (cfg["coaches"] ** 0.5)
        if is_festive_season:
            chart_release *= 0.40  # VIP & Official protocol consumes emergency berths
        if is_weekend:
            chart_release *= 0.75  # Higher weekend emergency demand
            
        total_clearing_capacity = expected_cleared + chart_release
        
        # True probability physics based on smooth clearing ratio and rush penalties
        ratio = total_clearing_capacity / (current_wl + 0.5)
        
        quota_shift = {"GNWL": 0.0, "RLWL": -0.85, "PQWL": -1.45}[quota]
        rush_pen = (1.15 if is_festive_season else 0.0) + (0.45 if is_weekend else 0.0)
        
        z = 1.85 * np.log(max(ratio, 0.05)) + quota_shift - rush_pen
        base_prob = 1.0 / (1.0 + np.exp(-z))
        
        # High likelihood conditions on GNWL when plenty of days remain and not festive
        if quota == "GNWL" and current_wl <= 2 and lead_time_days >= 5 and not is_festive_season:
            base_prob = max(base_prob, 0.95)
        elif quota == "GNWL" and current_wl <= 3 and lead_time_days >= 10 and not is_festive_season:
            base_prob = max(base_prob, 0.92)
                
        # Slight noise for real-world unannounced extra coaches or VIP surges
        noise = np.random.normal(0, 0.03)
        true_prob = float(np.clip(base_prob + noise, 0.01, 0.99))
        
        confirmed = 1 if random.random() < true_prob else 0
        
        records.append({
            "pnr_id": f"PNR{5000000000 + i}",
            "train_number": train.split(" ")[0],
            "train_name": train,
            "corridor": corridor,
            "train_category": category,
            "coach_class": coach_class,
            "quota": quota,
            "current_wl": current_wl,
            "lead_time_days": lead_time_days,
            "is_festive_season": is_festive_season,
            "is_weekend": is_weekend,
            "base_cancellation_rate": round(corr_info["base_cancellation_rate"], 3),
            "calculated_logit_prob": round(true_prob, 4),
            "status": "CONFIRMED" if confirmed == 1 else "DROPPED",
            "is_confirmed": confirmed
        })
        
    df = pd.DataFrame(records)
    out_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(out_dir, "pnr_clearing_dataset.csv")
    df.to_csv(csv_path, index=False)
    print(f"Realistic dataset generated at: {csv_path}")
    print(f"Total Records: {len(df)}")
    print(f"Confirmation Distribution: \n{df['is_confirmed'].value_counts(normalize=True)}")
    return csv_path

if __name__ == "__main__":
    generate_records()
