# intent_infer.py
# Multilingual intent parsing using a zero-shot NLI transformer (no regex).
# Works with Hindi/Urdu/English (and many more) out of the box.

from functools import lru_cache
from typing import Dict, List, Tuple, Optional
from transformers import pipeline
from rapidfuzz import process, fuzz

# --- Domain dictionaries (canonical labels you already use) ---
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

FIND_TYPES = [
    "hospital", "doctor", "clinic", "emergency", "pharmacy"
]

BASE_LABELS = ["near me", "find nearby", "closest", "nearby", "around me", "nearest"]

# You can change to any multilingual NLI model you prefer:
# - "joeddav/xlm-roberta-large-xnli" (good, big)
# - "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli" (fast+accurate)
# - "facebook/bart-large-mnli" (English, not ideal for hi/ur)
_MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

@lru_cache(maxsize=1)
def _nli() -> pipeline:
    """Zero-shot classifier (multilingual). Cached after first load."""
    return pipeline("zero-shot-classification", model=_MODEL_NAME, device_map="auto")

def _nli_pick(text: str, candidates: List[str], multi_label: bool = True) -> Dict[str, float]:
    """
    Run zero-shot classification and return {label: score} for all candidates.
    """
    if not text.strip():
        return {c: 0.0 for c in candidates}
    clf = _nli()
    out = clf(text, candidate_labels=candidates, multi_label=multi_label)
    # HF returns labels sorted by score — normalize to dict
    return {lab.lower(): float(score) for lab, score in zip(out["labels"], out["scores"])}

def _best_match(
    text: str,
    candidates: List[str],
    min_score: float = 0.40,
    fuzzy_floor: int = 85
) -> Optional[str]:
    """
    Pick best candidate by (1) NLI score then (2) fuzzy fallback.
    Returns canonical candidate or None.
    """
    scores = _nli_pick(text, candidates, multi_label=False)
    if scores:
        lab = max(scores, key=scores.get)
        if scores[lab] >= min_score:
            return lab
    # Fuzzy fallback helps when phrasing is very local/slang
    match, score, _ = process.extractOne(text, candidates, scorer=fuzz.WRatio)
    return match if score >= fuzzy_floor else None

def _multi_select(
    text: str,
    candidates: List[str],
    min_score: float = 0.45,
    topk: int = 3,
    fuzzy_floor: int = 87
) -> List[str]:
    """
    Select multiple applicable candidates (e.g., multiple insurances).
    Uses NLI multi_label + fuzzy backfill.
    """
    scores = _nli_pick(text, candidates, multi_label=True)
    selected = [c for c, s in scores.items() if s >= min_score]
    # Add fuzzy backfill if we got nothing
    if not selected:
        m, sc, _ = process.extractOne(text, candidates, scorer=fuzz.WRatio)
        if sc >= fuzzy_floor:
            selected = [m]
    # Limit to top-k by NLI score if there are many
    if selected and len(selected) > topk:
        selected = sorted(selected, key=lambda c: scores.get(c, 0.0), reverse=True)[:topk]
    return selected

def _is_near_me(text: str) -> Tuple[bool, float]:
    """
    Decide 'near me' intent.
    """
    scores = _nli_pick(text, BASE_LABELS, multi_label=True)
    score = max(scores.values()) if scores else 0.0
    return (score >= 0.40, score)

def _find_type(text: str) -> Optional[str]:
    """
    Hospital vs doctor vs clinic vs emergency vs pharmacy.
    """
    return _best_match(text, FIND_TYPES, min_score=0.40, fuzzy_floor=85)

def _pick_specialty(text: str) -> Optional[str]:
    return _best_match(text, SPECIALTIES, min_score=0.42, fuzzy_floor=86)

def _pick_insurances(text: str) -> List[str]:
    return _multi_select(text, INSURANCES, min_score=0.45, topk=3, fuzzy_floor=88)

def _debug_scores(text: str) -> List[Tuple[str, Dict[str, float]]]:
    """
    Helpful for logging what the model 'thought'.
    """
    return [
        ("near_me_scores", _nli_pick(text, BASE_LABELS, multi_label=True)),
        ("specialty_scores", _nli_pick(text, SPECIALTIES, multi_label=True)),
        ("insurance_scores", _nli_pick(text, INSURANCES, multi_label=True)),
        ("find_type_scores", _nli_pick(text, FIND_TYPES, multi_label=True)),
    ]

def to_intent_fields(text: str) -> Dict:
    """
    Public API: returns a dict that your app already understands.

    Returns
    -------
    {
        "near_me": bool,
        "specialty": Optional[str],
        "insurances": List[str],
        "find_type": Optional[str],
        "debug": List[Tuple[str, Any]]
    }
    """
    try:
        near, near_score = _is_near_me(text)
        spec = _pick_specialty(text)
        ins = _pick_insurances(text)
        ftype = _find_type(text)

        dbg = _debug_scores(text)
        dbg.append(("near_decision", {"near_me": near, "score": near_score}))
        dbg.append(("chosen", {"specialty": spec, "insurances": ins, "find_type": ftype}))

        return {
            "near_me": near,
            "specialty": spec,
            "insurances": ins,
            "find_type": ftype,
            "debug": dbg
        }
    except Exception as e:
        return {
            "near_me": False,
            "specialty": None,
            "insurances": [],
            "find_type": None,
            "debug": [("ml_error", str(e))]
        }
