# labels.py
SPECIALTIES = [
    "cardiology","neurology","orthopedics","gynecology","ent","ophthalmology",
    "dermatology","urology","nephrology","gastroenterology","oncology","pediatrics",
    "psychiatry","pulmonology","critical care","trauma","maternity"
]
INSURERS = [
    "star health","niva bupa","hdfc ergo","icici lombard","aditya birla","care health",
    "manipal cigna","sbi general","new india assurance","daman","oman insurance","axa",
    "metlife","aetna","nas","neuron","takaful emarat"
]

BASE_LABELS = ["FIND_NEARBY", "NEAR_ME"]
SPECIALTY_LABELS = [f"SPECIALTY::{s}" for s in SPECIALTIES]
INSURANCE_LABELS = [f"INSURANCE::{i}" for i in INSURERS]

ALL_LABELS = BASE_LABELS + SPECIALTY_LABELS + INSURANCE_LABELS
