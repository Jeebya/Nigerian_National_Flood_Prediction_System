import random
from datetime import datetime

def get_nigerian_states():
    """Return list of Nigerian states"""
    return [
        "Abia", "Adamawa", "Akwa Ibom", "Anambra", "Bauchi", "Bayelsa", 
        "Benue", "Borno", "Cross River", "Delta", "Ebonyi", "Edo", 
        "Ekiti", "Enugu", "FCT", "Gombe", "Imo", "Jigawa", "Kaduna", 
        "Kano", "Katsina", "Kebbi", "Kogi", "Kwara", "Lagos", "Nasarawa", 
        "Niger", "Ogun", "Ondo", "Osun", "Oyo", "Plateau", "Rivers", 
        "Sokoto", "Taraba", "Yobe", "Zamfara"
    ]

def generate_sample_data(state):
    """Generate sample flood prediction data for a given state"""
    
    # Base probabilities for different states (some states more flood-prone)
    high_risk_states = ["Rivers", "Bayelsa", "Delta", "Cross River", "Lagos"]
    medium_risk_states = ["Benue", "Kogi", "Niger", "Kaduna", "Taraba"]
    
    if state in high_risk_states:
        base_risk = random.uniform(60, 85)
        base_rainfall = random.uniform(15, 45)
        base_alerts = random.randint(2, 5)
    elif state in medium_risk_states:
        base_risk = random.uniform(30, 60)
        base_rainfall = random.uniform(8, 25)
        base_alerts = random.randint(0, 3)
    else:
        base_risk = random.uniform(10, 40)
        base_rainfall = random.uniform(2, 15)
        base_alerts = random.randint(0, 2)
    
    # Determine risk level
    if base_risk >= 70:
        risk_level = "High"
    elif base_risk >= 40:
        risk_level = "Medium"
    else:
        risk_level = "Low"
    
    # Generate comprehensive data
    data = {
        # Weather data
        'rainfall': base_rainfall,
        'rainfall_change': random.uniform(-5, 10),
        'temperature': random.uniform(22, 35),
        'humidity': random.uniform(60, 95),
        
        # Environmental data
        'ndvi': random.uniform(0.2, 0.8),
        'ndvi_change': random.uniform(-0.1, 0.1),
        'soil_moisture': random.uniform(20, 80),
        'water_level': random.uniform(1.2, 4.5),
        
        # Risk assessment
        'risk_level': risk_level,
        'risk_probability': base_risk,
        'flood_threshold': random.uniform(25, 50),
        'active_alerts': base_alerts,
        
        # Population data
        'population_at_risk': random.randint(10000, 500000),
        'evacuation_centers': random.randint(5, 25),
        
        # Infrastructure
        'monitoring_stations': random.randint(3, 15),
        'communication_coverage': random.uniform(70, 95),
        
        # Prediction confidence
        'model_confidence': random.uniform(75, 95),
        'data_quality': random.uniform(80, 98),
        
        # Time stamps
        'last_update': datetime.now(),
        'next_update': random.randint(15, 60)  # minutes
    }
    
    return data

def generate_historical_data(state, years=5):
    """Generate historical flood data for visualization"""
    historical = []
    for year in range(2019, 2019 + years):
        events = random.randint(0, 8)
        affected = events * random.randint(1000, 15000)
        economic_loss = events * random.randint(50000, 500000)  # USD
        
        historical.append({
            'year': year,
            'flood_events': events,
            'people_affected': affected,
            'economic_loss_usd': economic_loss,
            'fatalities': random.randint(0, events * 2) if events > 0 else 0
        })
    
    return historical

def generate_prediction_data(days=7):
    """Generate prediction data for next few days"""
    predictions = []
    base_prob = random.uniform(20, 60)
    
    for day in range(days):
        # Add some variation but keep it realistic
        variation = random.uniform(-10, 15)
        probability = max(5, min(90, base_prob + variation))
        rainfall = random.uniform(0, 30)
        temperature = random.uniform(24, 32)
        
        predictions.append({
            'day': day + 1,
            'flood_probability': probability,
            'predicted_rainfall': rainfall,
            'temperature': temperature,
            'confidence': random.uniform(70, 90)
        })
        
        # Gradually change base probability for next iteration
        base_prob += random.uniform(-5, 5)
    
    return predictions

def get_alert_templates():
    """Return standard alert message templates"""
    return {
        "high": {
            "english": "🚨 URGENT FLOOD ALERT: Immediate evacuation required. Move to higher ground now. Follow designated evacuation routes.",
            "hausa": "🚨 GAGGAGAR AMBALIYA: Ana bukatar ficewa nan da nan. Ku tafi wuraren da suka fi tsayi yanzu.",
            "yoruba": "🚨 IKO OMIRIN PAJAWIRI: E lo si ibi giga ni bayi. E tele ipa ti a yan fun ipadanu.",
            "igbo": "🚨 OKE OMUMU IDI: Kwapunu gaa ebe di elu ugbua. Soro uzo ndi a hoputara."
        },
        "medium": {
            "english": "⚠️ FLOOD WARNING: Prepare for possible flooding. Secure belongings and avoid low areas.",
            "hausa": "⚠️ GARGADIN AMBALIYA: Ku shirya don yuwuwar ambaliya. Ku tsare kayayyakinku.",
            "yoruba": "⚠️ IKO OMIRIN: E mura fun omirin to le waye. E pa nkan yin mo.",
            "igbo": "⚠️ OKE IDI: Jikerenu maka iju mmiri nwere ike ime. Chekwaa ihe unu."
        },
        "low": {
            "english": "ℹ️ FLOOD ADVISORY: Stay alert. Monitor weather updates and be prepared.",
            "hausa": "ℹ️ SHAWARAR AMBALIYA: Ku kasance a hankali. Ku sa ido kan yanayin yanayi.",
            "yoruba": "ℹ️ IFOWE OMIRIN: E wa ni isokan. E tele awon isokan oju-ojo.",
            "igbo": "ℹ️ NKUZI IDI: Noonu na nche. Lezienun akuko ihu igwe."
        }
    }