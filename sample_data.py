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
    
    # Base probabilities for different states (some states more
