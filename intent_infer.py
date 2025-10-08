# intent_infer.py  — zero-shot multilingual intents (no local model folder)
from functools import lru_cache
from typing import Dict, List, Tuple
import re

SPECIALTIES = [
    "cardiology","neurology","orthopedics","gynecology","ent","ophthalmology",
    "dermatology","urology","nephrology","gastroenterology","oncology","pediatrics",
    "psychiatry","pulmonology","critical care","trauma","maternity"
]
INSURANCES = [
    "star health","niva bupa","hdfc ergo","icici lombard","aditya birla","care health",
    "manipal cigna","sbi general","new india assurance","daman","oman insurance",
    "axa","metlife","aetna","nas","neuron","takaful emarat"
]
BASE_LABELS = ["find_nearby","near_me"]
CANDIDATE_LABELS = BASE_LABELS + [f"specialty={s}" for s in SPECIALTIES] + [f"insurance={i}" for i in INSURANCES]

NEAR_ME_REGEX = re.compile(
    r"(near\s*(me|here)|nearby|closest|around(\s*me)?|close\s*to\s*me|"
    r"के\s*(पास|करीब)|न(ज़|ज)दीक|आसपास|"
    r"کے\s*(قریب|پاس)|نزدیک|قریب)", re.I
)

MODEL_ID = "joeddav/xlm-roberta-large-xnli"   # ✅ public multilingual NLI (zero-shot)

def _safe_pipeline():
    try:
        from transformers import pipeline
        return pipeline("zero-shot-classification", model=MODEL_ID)
    except Exception:
        return None

@lru_cache(maxsize=1)
def _clf():
    return _safe_pipeline()

def _zero_shot(text: str) -> Dict[str, float]:
    if not text or not text.strip():
        return {}
    clf = _clf()
    if clf is None:
        # Offline / no transformers: return empty scores so app falls back to rules
        return {lab: 0.0 for lab in CANDIDATE_LABELS}
    res = clf(text, candidate_labels=CANDIDATE_LABELS, multi_label=True)
    scores = {lab: float(score) for lab, score in zip(res["labels"], res["scores"])}
    return {lab: scores.get(lab, 0.0) for lab in CANDIDATE_LABELS}

def _pick_specialty(scores: Dict[str, float], tau: float) -> Tuple[str | None, float]:
    best_lab, best_p = None, 0.0
    for s in SPECIALTIES:
        p = scores.get(f"specialty={s}", 0.0)
        if p > best_p:
            best_lab, best_p = s, p
    return (best_lab, best_p) if best_p >= tau else (None, best_p)

def _pick_insurances(scores: Dict[str, float], tau: float) -> List[Tuple[str, float]]:
    outs: List[Tuple[str, float]] = []
    for ins in INSURANCES:
        p = scores.get(f"insurance={ins}", 0.0)
        if p >= tau:
            outs.append((ins, p))
    outs.sort(key=lambda x: x[1], reverse=True)
    return outs

def to_intent_fields(
    text: str,
    tau_near: float = 0.60,
    tau_spec: float = 0.65,
    tau_ins: float = 0.70
):
    """
    Returns:
      near_me: bool
      specialty: str | None
      insurance_list: [str]
      find_nearby: bool
      ml_dbg: [(label, prob)]
      ml_probs: {label: prob}
    """
    scores = _zero_shot(text)

    p_near = scores.get("near_me", 0.0)
    p_find = scores.get("find_nearby", 0.0)
    if NEAR_ME_REGEX.search(text or ""):
        p_near = max(p_near, 0.90)

    near_me = p_near >= tau_near
    find_nearby = p_find >= 0.50

    spec, spec_p = _pick_specialty(scores, tau_spec)
    ins_tuples = _pick_insurances(scores, tau_ins)
    ins_list = [n for (n, _) in ins_tuples]

    ml_dbg = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:10]
    return near_me, spec, ins_list, find_nearby, ml_dbg, scores
