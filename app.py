# app.py — Multilingual (Hi/Ur/En) voice → robust location extraction → EN normalization → geocode
# → specialty-aware nearby search + chip rendering + CLICKABLE map links
import math
import io
import re
from urllib.parse import quote_plus
from gtts import gTTS           # pip install gTTS
import base64
from rapidfuzz import fuzz

# === ML intent + logging (NEW) ===
from intent_infer import to_intent_fields
from logging_util import log_usage

# --- ML result normalizer (handles tuple/list/dict and varying lengths)
def _safe_to_intent_fields(text):
    """
    Normalize intent_infer.to_intent_fields(text) to a 5-tuple:
    (near_me: bool, specialty: str|None, insurance_list: list[str], find_type: str|None, debug: list)
    """
    try:
        ret = to_intent_fields(text)
    except Exception as e:
        return False, None, [], None, [("ml_error", str(e))]

    if isinstance(ret, dict):
        near = bool(ret.get("near_me") or ret.get("near") or ret.get("is_near_me"))
        spec = ret.get("specialty") or ret.get("spec")
        ins  = ret.get("insurances") or ret.get("insurance") or []
        if isinstance(ins, str): ins = [ins]
        find = ret.get("find_type") or ret.get("find")
        dbg  = ret.get("debug") or ret.get("labels") or ret.get("raw") or []
        return near, spec, ins, find, dbg

    if isinstance(ret, (list, tuple)):
        L = list(ret)
        while len(L) < 5:
            L.append([] if len(L) == 3 else None)  # pad to 5
        if len(L) > 5:
            base_dbg = L[4] if L[4] is not None else []
            if not isinstance(base_dbg, list):
                base_dbg = [base_dbg]
            base_dbg.extend(L[5:])
            L = L[:4] + [base_dbg]
        near, spec, ins, find, dbg = L[:5]
        if ins is None: ins = []
        if isinstance(ins, str): ins = [ins]
        if dbg is None: dbg = []
        return bool(near), spec, ins, find, dbg

    return False, None, [], None, [("ml_unexpected_type", type(ret).__name__)]


import pandas as pd
import streamlit as st
from psycopg2 import connect
from psycopg2.extras import RealDictCursor

from streamlit_mic_recorder import mic_recorder
import speech_recognition as sr
from geopy.geocoders import Nominatim
import spacy
from googletrans import Translator  # pip install googletrans==4.0.0rc1
try:
    from unidecode import unidecode   # pip install Unidecode
except Exception:
    unidecode = None

# ------- Models / Tools -------
try:
    nlp = spacy.load("xx_ent_wiki_sm")
except Exception:
    import os
    os.system("python -m spacy download xx_ent_wiki_sm")
    nlp = spacy.load("xx_ent_wiki_sm")

# Browser geolocation
try:
    from streamlit_js_eval import get_geolocation
    JS_GEO_AVAILABLE = True
except Exception:
    JS_GEO_AVAILABLE = False

st.set_page_config(page_title="Nearby Finder 🌍", page_icon="📍", layout="wide")
st.title("📍 MIT Voice Nearby Finder (Hindi | Urdu | English)")

# Unique session id for logging (NEW)
if "_sid" not in st.session_state:
    import time
    st.session_state["_sid"] = str(int(time.time()*1000))

# --- Persisted intent (so voice/text survives until you click Find Nearby)
if "intent_loc" not in st.session_state:
    st.session_state["intent_loc"] = None
if "intent_spec" not in st.session_state:
    st.session_state["intent_spec"] = None
if "intent_insur" not in st.session_state:
    st.session_state["intent_insur"] = None

# ------- Sidebar -------
with st.sidebar:
    st.header("Database")
    default_dsn = st.secrets.get("DATABASE_URL", "postgresql://postgres:YOURPASS@localhost:5432/nearby_db")
    db_dsn = st.text_input("Postgres DSN", value=default_dsn, type="password")
    st.markdown("---")
    st.header("Query Options")
    use_postgis = st.toggle("Use PostGIS (faster + indexable)", value=True)
    only_hospitals = st.toggle("Only hospitals", value=False)
    radius_km = st.slider("Search radius (km)", 1, 200, 10)
    limit = st.slider("Max results", 5, 200, 50)
    st.markdown("---")
    map_provider = st.selectbox("Map provider", ["Google", "OpenStreetMap", "Bing"], index=0)

# ------- Globals -------
_geolocator = Nominatim(user_agent="nearby_finder_multilingual")
translator = Translator()

# -------------------------
# Helpers
# -------------------------
def _clean_spaces(s: str) -> str:
    return " ".join(s.split()).strip()

def build_map_url(lat: float, lon: float, name: str | None = None, provider: str = "Google") -> str:
    """Return a map URL for a given point."""
    if provider == "Google":
        q = f"{lat},{lon}" if not name else quote_plus(f"{name} {lat},{lon}")
        return f"https://www.google.com/maps/search/?api=1&query={q}"
    if provider == "OpenStreetMap":
        return f"https://www.openstreetmap.org/?mlat={lat}&mlon={lon}#map=17/{lat}/{lon}"
    if provider == "Bing":
        return f"https://bing.com/maps?cp={lat}~{lon}&lvl=16"
    return f"https://www.google.com/maps/search/?api=1&query={lat},{lon}"

def transcribe_multilingual(wav_bytes):
    """Transcribe Hindi/Urdu/English (tries multiple locales)."""
    if not wav_bytes:
        return None
    r = sr.Recognizer()
    with sr.AudioFile(io.BytesIO(wav_bytes)) as source:
        audio = r.record(source)

    for lang in ["hi-IN", "ur-IN", "en-IN", "en-US"]:
        try:
            text = r.recognize_google(audio, language=lang)
            if text:
                st.info(f"Detected language: {lang}")
                return text
        except sr.UnknownValueError:
            continue
        except Exception as e:
            st.warning(f"Speech recognition failed for {lang}: {e}")
    return None

def _strip_filler(text: str) -> str:
    """Remove common filler phrases across Hindi/Urdu/English (incl. romanized)."""
    t = " " + text.lower() + " "
    fillers = [
        # English
        " tell me ", " show me ", " find ", " please ", " places ", " place ", " nearby ",
        " near ", " around ", " close to ", " closest to ", " at ", " in ", " within ",
        # Hindi (Devanagari)
        " बताओ ", " जगहें ", " जगह ", " के पास ", " के नजदीक ", " के नज़दीक ", " आसपास ", " पास में ",
        # Romanized Hindi/Urdu
        " ke paas ", " ke pass ", " ke nazdeek ", " ke nazdik ", " aaspaas ", " aspas ", " paas me ", " pass me ",
        # Urdu (Arabic)
        " کے پاس ", " کے قریب ", " نزدیک ", " اردگرد ", " बताओ "
    ]
    for f in fillers:
        t = t.replace(f, " ")
    return _clean_spaces(t.title())

# ---------- Clarify UI helpers ----------
def _mk_buttons(label: str, options: list[str], key_prefix: str) -> str | None:
    st.caption(label)
    cols = st.columns(min(4, max(1, len(options))))
    choice = None
    for i, opt in enumerate(options):
        if cols[i % len(cols)].button(opt, key=f"{key_prefix}_{i}"):
            choice = opt
    return choice

def disambiguate_entities(options: list[str]) -> str | None:
    st.warning("Which city did you mean?")
    return _mk_buttons("Possible places I heard", options, key_prefix="ambig_pick")

def _nearby_presets_for(city_hint: str | None = None) -> list[str]:
    base = ["City Center", "Railway Station", "Airport", "Main Market", "Bus Stand", "Hospital"]
    if city_hint:
        return [f"{city_hint} {x}" for x in base] + base
    return base

def _reverse_city(lat: float, lon: float) -> str | None:
    try:
        loc = _geolocator.reverse((lat, lon), language="en", timeout=6)
        if not loc:
            return None
        ad = getattr(loc, "raw", {}).get("address", {})
        return ad.get("city") or ad.get("town") or ad.get("village") or ad.get("state_district") or ad.get("state")
    except Exception:
        return None

def ask_for_clarity(reason: str, lat: float | None, lon: float | None, last_heard: str | None = None) -> str | None:
    """Show friendly clarify UI and return a new text query if the user clicks/types."""
    st.warning(reason)
    if last_heard:
        st.caption(f"🎧 I heard: “{last_heard}”")

    city_hint = _reverse_city(lat, lon) if (lat is not None and lon is not None) else None
    st.write("Try one of these, or type again:")

    suggestions = []
    if city_hint:
        suggestions += _nearby_presets_for(city_hint)
    suggestions += ["Jaipur Airport", "Delhi Connaught Place", "Karachi Airport", "Hyderabad Railway Station"]

    # de-dup & trim
    seen, uniq = set(), []
    for s in suggestions:
        if s not in seen:
            seen.add(s); uniq.append(s)
    uniq = uniq[:8]

    picked = _mk_buttons("Quick picks", uniq, key_prefix="clarify_pick")
    manual = st.text_input("Or type a clearer place (e.g., 'Malviya Nagar Jaipur' or 'DLF Phase 3 Gurugram')", key="clarify_input")

    if picked:
        return picked
    if manual and manual.strip():
        return manual.strip()
    return None
# ---------- /Clarify helpers ----------
def _normalize_for_matching(t: str) -> str:
    """Translate → transliterate (if needed) → lowercase."""
    t2 = t or ""
    try:
        t2 = translator.translate(t2, dest="en").text
    except Exception:
        pass
    if any(ord(ch) > 127 for ch in t2) and unidecode:
        t2 = unidecode(t2)
    return t2.lower().strip()

# Canonical specialties and **rich aliases** (EN + common Hindi/Urdu)
SPECIALTY_ALIASES = {
    "cardiology": [
        "cardio", "cardiology", "cardiac", "heart", "heart doctor", "heart specialist",
        "ctvs", "cardio dept", "cardiac care", "cardiologist",
        "कार्डियोलॉजी", "कार्डियोलोजी", "दिल", "हृदय",
        "امراض قلب", "دل"
    ],
    "neurology": ["neuro", "neurology", "brain", "neuro dept", "neurologist", "نئیورولوجی", "न्यूरोलॉजी"],
    "orthopedics": ["ortho", "orthopedic", "orthopaedic", "bone", "bone doctor", "ऑर्थोपेडिक", "ہڈی"],
    "gynecology": ["gyn", "gynecology", "gynaecology", "women", "obgyn", "स्त्री रोग", "गायनी", "گائنی"],
    "ent": ["ent", "ear", "nose", "throat", "ईएनटी", "کان ناک گلا"],
    "ophthalmology": ["ophthalmology", "eye", "eye doctor", "आँख", "چشم"],
    "dermatology": ["dermatology", "derma", "skin", "त्वचा", "جلد"],
    "urology": ["urology", "urologist"],
    "nephrology": ["nephrology", "kidney", "किडनी", "گردہ"],
    "gastroenterology": ["gastro", "gastroenterology", "stomach"],
    "oncology": ["oncology", "cancer", "कैंसर", "آنکولوجی"],
    "pediatrics": ["pediatric", "pediatrics", "child", "children", "बाल रोग", "پیڈیاٹرکس"],
    "psychiatry": ["psychiatry", "mental"],
    "pulmonology": ["pulmonology", "lung", "फेफड़े", "پھیپھڑے"],
    "critical care": ["icu", "critical", "critical care"],
    "trauma": ["trauma", "emergency"],
    "maternity": ["maternity", "obstetrics", "obgyn"],
}

def detect_specialty_fuzzy(text: str, threshold: int = 75):
    """
    Return (canon, score, matched_alias) using fuzzy partial matching.
    threshold: 0–100 (higher = stricter)
    """
    if not text:
        return None, 0, None
    t_norm = _normalize_for_matching(text)

    best = (None, 0, None)  # (canon, score, alias)
    for canon, aliases in SPECIALTY_ALIASES.items():
        for alias in aliases:
            score = fuzz.partial_ratio(_normalize_for_matching(alias), t_norm)
            if score > best[1]:
                best = (canon, score, alias)

    return best if best[1] >= threshold else (None, best[1], best[2])

# Canonical insurances and rich aliases (India + UAE + generic)
INSURANCE_ALIASES = {
    "star health": ["star health", "starhealth", "star", "स्टार हेल्थ"],
    "niva bupa": ["niva bupa", "max bupa", "bupa", "नीवा बू्पा", "मैक्स बू्पा"],
    "hdfc ergo": ["hdfc ergo", "ergo", "एचडीएफसी", "एर्गो"],
    "icici lombard": ["icici lombard", "icici", "लोम्बार्ड"],
    "aditya birla": ["aditya birla", "birla health", "एबीएचआईसीएल"],
    "care health": ["care health", "religare", "care", "केयर हेल्थ"],
    "manipal cigna": ["manipal cigna", "cigna", "मणिपाल सिग्ना"],
    "sbi general": ["sbi general", "sbi", "एसबीआई"],
    "new india assurance": ["new india assurance", "nia", "न्यू इंडिया"],
    # UAE / GCC & global:
    "daman": ["daman", "thiqa", "دامان", "ثقة"],
    "oman insurance": ["oman insurance", "oman", "ओमान इंश्योरेंस"],
    "axa": ["axa", "axa gulf", "जीआईजी axa", "gig axa"],
    "metlife": ["metlife", "मेटलाइफ"],
    "aetna": ["aetna", "एटना"],
    "nas": ["nas", "nas tpa"],
    "neuron": ["neuron", "neuron tpa"],
    "takaful emarat": ["takaful emarat", "emarat"],
}

def detect_insurance_fuzzy(text: str, threshold: int = 75):
    """
    Return (canon, score, matched_alias) using fuzzy partial matching over INSURANCE_ALIASES.
    """
    if not text:
        return None, 0, None
    t_norm = _normalize_for_matching(text)

    best = (None, 0, None)  # (canon, score, alias)
    for canon, aliases in INSURANCE_ALIASES.items():
        for alias in aliases:
            score = fuzz.partial_ratio(_normalize_for_matching(alias), t_norm)
            if score > best[1]:
                best = (canon, score, alias)

    return best if best[1] >= threshold else (None, best[1], best[2])

NEAR_ME_PATTERNS = [
    # English
    re.compile(r"\bnear(?:\s*by)?\s*(me|here|my\s*area)?\b", re.I),
    re.compile(r"\bclosest\s*(to\s*me)?\b", re.I),
    re.compile(r"\baround(\s*me| here)?\b", re.I),
    re.compile(r"\bclose\s*to\s*me\b", re.I),
    re.compile(r"\bnearby\b", re.I),

    # Hindi (Devanagari) and romanized
    re.compile(r"पास\s*(में|ही)?", re.I),
    re.compile(r"के\s*(पास|करीब)", re.I),
    re.compile(r"न(ज़|ज)दीक(\s*में)?", re.I),
    re.compile(r"आसपास(\s*में)?", re.I),
    re.compile(r"\bmere\s*(aas?paas|nazd(?:ee|i)k|paas)\b", re.I),
    re.compile(r"\b(aas?paas|nazd(?:ee|i)k|paas)\s*me(i|n)?\b", re.I),

    # Urdu (Arabic) and romanized
    re.compile(r"کے\s*قریب", re.I),
    re.compile(r"کے\s*پاس", re.I),
    re.compile(r"نزدیک(\s*میں)?", re.I),
    re.compile(r"قریب(\s*میں)?", re.I),
    re.compile(r"میرے\s*(قریب|पاس|پاس)", re.I),
]

def near_me_match(text: str):
    """Return (flag, score, match_text)."""
    t = text or ""
    for pat in NEAR_ME_PATTERNS:
        m = pat.search(t)
        if m:
            term = m.group(0)
            # Simple scoring heuristic: explicit 'me' / 'मेरे' / 'میرے' → 100, else 90
            strong_markers = (" me", "मेरे", "میرے")
            score = 100 if any(s in term for s in strong_markers) else 90
            return True, score, term
    return False, 0, None

def show_intent_debug(raw_text: str, loc_candidate: str | None):
    spec_dbg = st.session_state.get("__spec_dbg") or {}
    near_flag, near_score, near_match = near_me_match(raw_text or "")
    ins_dbg = st.session_state.get("__ins_dbg") or {}

    # quick entity peek
    try:
        doc = nlp(raw_text or "")
        ents = [f"{e.text} ({e.label_})" for e in doc.ents if e.label_ in ("LOC", "GPE", "FAC")]
    except Exception:
        ents = []

    with st.expander("🧪 Debug: intent understanding", expanded=False):
        st.write({
            "raw_text": raw_text,
            "normalized_en": _normalize_for_matching(raw_text or ""),
            "specialty_guess": spec_dbg.get("canon"),
            "specialty_score": spec_dbg.get("score"),
            "specialty_matched_alias": spec_dbg.get("alias"),
            "near_me": near_flag,
            "near_me_score": near_score,
            "near_me_match": near_match,
            "location_candidate": loc_candidate,
            "ner_entities": ents[:6],
            "geo_lat_lon": (st.session_state.get("_lat"), st.session_state.get("_lon")),
            "insurance_guess": ins_dbg.get("canon"),
            "insurance_score": ins_dbg.get("score"),
            "insurance_matched_alias": ins_dbg.get("alias"),
            "ml_dbg": st.session_state.get("__ml_dbg"),
        })

def text_mentions_near_me(text: str) -> bool:
    flag, _, _ = near_me_match(text)
    return flag

# ---------- Big cities only + location sanity ----------
STOP_LOC_TOKENS = {
    # English
    "in","at","to","from","here","there","near","nearby","around","area","me","my","home","office",
    # Hindi (Devanagari)
    "में","मे","यहाँ","यहां","वहाँ","वहां","पास","आसपास","नज़दीक","नजदीक",
    # Romanized Hindi/Urdu
    "mein","me","mai","yahaan","yahan","wahaan","wahan","ke","ke paas","nazdeek","nazdik","paas",
    # Urdu (Arabic)
    "میں","یہاں","وہاں","قریب","پاس"
}

def _strip_accents_lower(s: str) -> str:
    try:
        t = translator.translate(s, dest="en").text
    except Exception:
        t = s
    if unidecode:
        t = unidecode(t)
    return (t or "").strip().lower()

def is_bad_location(candidate: str) -> bool:
    """Reject deictics/prepositions and too-short junk."""
    if not candidate:
        return True
    c = (candidate or "").strip()
    if len(c) < 3:
        return True
    if c.lower() in STOP_LOC_TOKENS:
        return True
    c_norm = _strip_accents_lower(c)
    if c_norm in STOP_LOC_TOKENS:
        return True
    tokens = [t for t in re.split(r"\s+", c_norm) if t]
    return bool(tokens and all(t in STOP_LOC_TOKENS for t in tokens))

# Curated big cities (extend as needed)
BIG_CITIES = [
    # UAE
    "Abu Dhabi","Dubai","Sharjah","Ajman","Fujairah","Ras Al Khaimah","Umm Al Quwain",
    # India
    "New Delhi","Delhi","Mumbai","Bengaluru","Bangalore","Hyderabad","Chennai",
    "Kolkata","Pune","Ahmedabad","Jaipur","Surat","Lucknow","Noida","Gurugram",
    # Pakistan
    "Karachi","Lahore","Islamabad","Rawalpindi","Faisalabad","Peshawar",
]

def detect_big_city_fuzzy(raw_text: str, threshold: int = 85) -> str | None:
    """Return a big city name if it fuzzily matches the text."""
    t = _strip_accents_lower(raw_text or "")
    best_city, best_score = None, 0
    for city in BIG_CITIES:
        score = fuzz.partial_ratio(_strip_accents_lower(city), t)
        if score > best_score:
            best_city, best_score = city, score
    return best_city if best_score >= threshold else None

def geocode_city_only(name: str, country_bias: str | None = None):
    """
    Prefer city-level features; reject town/village/hamlet/suburb.
    Tries to 'lift' small places to their containing city.
    """
    try:
        query = {"city": name}
        if country_bias:
            loc = _geolocator.geocode(query, addressdetails=True, exactly_one=True, timeout=10, country_codes=country_bias)
        else:
            loc = _geolocator.geocode(query, addressdetails=True, exactly_one=True, timeout=10)
        if not loc:
            loc = _geolocator.geocode(name, addressdetails=True, exactly_one=True, timeout=10)
        if not loc:
            return None, None, None

        raw = getattr(loc, "raw", {})
        ftype = (raw.get("type") or "").lower()           # city/town/village/hamlet/suburb...
        fclass = (raw.get("class") or "").lower()         # place/boundary
        addr = raw.get("address", {}) or {}

        allowed = {"city", "metropolis", "state_capital", "municipality"}
        if fclass == "place" and ftype not in allowed:
            # lift to nearest city from address if possible
            city_from_addr = addr.get("city") or addr.get("town")
            if city_from_addr and city_from_addr.lower() != (name or "").lower():
                return geocode_city_only(city_from_addr, country_bias)
            return None, None, None

        return float(loc.latitude), float(loc.longitude), loc.address
    except Exception as e:
        st.warning(f"City geocoding failed: {e}")
        return None, None, None

# ---------- Location extraction & intent ----------
def extract_location_from_text(text: str) -> str | None:
    """Extract a location string from raw text (any of Hi/Ur/En or mixed)."""
    original = text.strip()
    lower = original.lower()

    # 1) NER on original
    doc = nlp(original)
    ents = [ent.text for ent in doc.ents if ent.label_ in ("LOC", "GPE", "FAC")]

    # If multiple distinct entities, ask the user to pick one
    uniq = []
    for e in ents:
        e_clean = _clean_spaces(e)
        if e_clean and e_clean.lower() not in [u.lower() for u in uniq]:
            uniq.append(e_clean)
    if len(uniq) > 1:
        pick = disambiguate_entities(uniq)
        if pick:
            return pick

    candidate = _clean_spaces(ents[-1]) if ents else None

    # 2) Regex rules if NER missed
    if not candidate:
        m = re.search(r"(.+?)\s+(के पास|के नजदीक|के नज़दीक|आसपास|पास में)\b", lower)
        if m: candidate = _clean_spaces(original[m.start(1):m.end(1)])
        if not candidate:
            m = re.search(r"(के पास|के नजदीक|के नज़दीक|आसपास|पास में)\s+(.+)", lower)
            if m: candidate = _clean_spaces(original[m.start(2):m.end(2)])

    if not candidate:
        m = re.search(r"(.+?)\s+(کے पास|کے قریب|نزدیک|اردگرد)\b", lower)
        if m: candidate = _clean_spaces(original[m.start(1):m.end(1)])
        if not candidate:
            m = re.search(r"(کے پاس|کے قریب|نزدیک|اردگرد)\s+(.+)", lower)
            if m: candidate = _clean_spaces(original[m.start(2):m.end(2)])

    if not candidate:
        m = re.search(r"(.+?)\s+(ke paas|ke pass|ke nazdeek|ke nazdik|aaspaas|aspas|paas me|pass me)\b", lower)
        if m: candidate = _clean_spaces(original[m.start(1):m.end(1)])
        if not candidate:
            m = re.search(r"(ke paas|ke pass|ke nazdeek|ke nazdik|aaspaas|aspas|paas me|pass me)\s+(.+)", lower)
            if m: candidate = _clean_spaces(original[m.start(2):m.end(2)])

    if not candidate:
        m = re.search(r"\b(near|around|close to|nearest to)\s+(.+)", lower)
        if m: candidate = _clean_spaces(original[m.start(2):m.end(2)])
        if not candidate:
            m = re.search(r"(.+?)\s+(near|around|close to|nearest to)\b", lower)
            if m: candidate = _clean_spaces(original[m.start(1):m.end(1)])
        if not candidate:
            m = re.search(r"\b(in|at|to)\s+(.+)", lower)
            if m: candidate = _clean_spaces(original[m.start(2):m.end(2)])

    if not candidate:
        candidate = _strip_filler(original)

    return candidate if candidate else None

def extract_intent(text: str):
    """
    Extracts: (city/location, specialty, near_me flag, insurance)
    Supports multilingual (Hi/Ur/En) and DB-aware matching.
    """
    if not text:
        return None, None, False

    # Step 1: Detect if "near me" present
    near_me = text_mentions_near_me(text)

    # Step 2: Detect specialty (e.g. cardiology, ortho, etc.)
    spec_canon, spec_score, spec_alias = detect_specialty_fuzzy(text)
    specialty = spec_canon
    st.session_state["__spec_dbg"] = {"canon": spec_canon, "score": spec_score, "alias": spec_alias}

    # Insurance detection
    ins_canon, ins_score, ins_alias = detect_insurance_fuzzy(text)
    insurance = ins_canon
    st.session_state["__ins_dbg"] = {"canon": ins_canon, "score": ins_score, "alias": ins_alias}

    # Step 3: Try to extract a city/location name
    big_city = detect_big_city_fuzzy(text)
    loc_candidate = big_city or extract_location_from_text(text)

    # Step 3.1: Sanity filter + normalize
    if loc_candidate:
        if is_bad_location(loc_candidate):
            loc_candidate = None
        else:
            loc_candidate = normalize_to_english(loc_candidate)

    # Step 5: Translate to English to catch multi-language mixed text
    try:
        text_en = translator.translate(text, dest="en").text.lower()
    except Exception:
        text_en = text.lower()

    # Step 6: Additional city match from known UAE/India list
    KNOWN_CITIES = [
        "abu dhabi", "dubai", "ajman", "sharjah", "fujairah", "ras al khaimah", "umm al quwain",
        "delhi", "jaipur", "mumbai", "karachi", "hyderabad"
    ]
    for city in KNOWN_CITIES:
        if city in text_en and (not loc_candidate or city not in loc_candidate.lower()):
            loc_candidate = city.title()
            break

    return loc_candidate, specialty, near_me, insurance

def normalize_to_english(place_raw: str) -> str:
    """
    Force English string:
      1) googletrans to English
      2) If still non-ASCII, Unidecode transliteration (if available)
      3) Map common Hindi words to English
      4) Title-case tidy
    """
    candidate = place_raw.strip()

    try:
        candidate = translator.translate(candidate, dest="en").text
    except Exception:
        pass

    if any(ord(ch) > 127 for ch in candidate) and unidecode:
        candidate = unidecode(candidate)

    repl = {
        "airpot": "airport",
        "aerodrome": "airport",
        "airport": "Airport",
        "railway station": "Railway Station",
        "station": "Station",
        "hospital": "Hospital",
        "temple": "Temple",
        "market": "Market",
        "jaipur": "Jaipur",
        "delhi": "Delhi",
        "mumbai": "Mumbai",
        "karachi": "Karachi",
        "hyderabad": "Hyderabad",
        "lucknow": "Lucknow",
        "agra": "Agra",
    }
    low = candidate.lower()
    for k, v in repl.items():
        low = re.sub(rf"\b{k}\b", v, low)
    candidate = _clean_spaces(low.title())

    st.caption(f"🌐 Normalized to English: {candidate}")
    return candidate

# -------------------------
# Geocoding Helpers
# -------------------------
def geocode_place(place_en: str):
    """Try geocoding a place name in English."""
    try:
        loc = _geolocator.geocode(place_en, addressdetails=False, timeout=10)
        if loc:
            return float(loc.latitude), float(loc.longitude), loc.address
    except Exception as e:
        st.warning(f"Geocoding failed: {e}")
    return None, None, None

def geocode_try_variants(place_en: str):
    """Try a few sensible variants if the first geocode fails."""
    variants = {place_en}
    tokens = place_en.split()

    if "Airport" in tokens and len(tokens) <= 4:
        try:
            city = _clean_spaces(place_en.replace("Airport", ""))
            if city:
                variants.add(f"{city} Airport")
                variants.add(f"Airport {city}")
        except Exception:
            pass

    if len(tokens) > 1:
        variants.add(tokens[0])
        variants.add(tokens[-1])

    for v in list(variants):
        lat, lon, disp = geocode_place(v)
        if lat:
            return lat, lon, disp, v

    return None, None, None, place_en

# -------------------------
# 🔊 Voice summary for results
# -------------------------
def speak_results(df, spec_col=None):
    """Generate spoken summary (hospital name + specialties + distance) and play via Streamlit."""
    if df is None or df.empty:
        return

    summary_lines = []
    for _, row in df.iterrows():
        name = str(row.get("name", "")).strip()
        dist = round(float(row.get("distance_km", 0)), 2)
        specs = []
        val = row.get(spec_col)
        if isinstance(val, list):
            specs = val
        elif isinstance(val, str):
            if val.startswith("{") and val.endswith("}"):
                specs = [x.strip() for x in val[1:-1].split(",") if x.strip()]
            else:
                specs = [x.strip() for x in val.split(",") if x.strip()]
        specs_text = ", ".join(specs[:4])
        summary_lines.append(f"{name}, specialties: {specs_text}, distance {dist} kilometers from you.")

    text = " . ".join(summary_lines)
    if not text.strip():
        return

    try:
        mp3_bytes = io.BytesIO()
        tts = gTTS(text=text, lang="en", slow=False)
        tts.write_to_fp(mp3_bytes)
        mp3_bytes.seek(0)
        st.markdown("### 🔊 Audio Summary")
        st.audio(mp3_bytes, format="audio/mp3")
    except Exception as e:
        st.error(f"Audio generation failed: {e}")

# -------------------------
# UI: Choose Location
# -------------------------
st.subheader("1️⃣ Choose Location")

col1, col2, col3 = st.columns([1, 1, 2])
colA, colB = st.columns(2)
with colA:
    if st.button("🧹 Reset detected city/specialty/insurance"):
        st.session_state["intent_loc"] = None
        st.session_state["intent_spec"] = None
        st.session_state["intent_insur"] = None
        st.success("Cleared voice/text-detected filters.")

with col1:
    lat = st.number_input("Latitude", format="%.6f", value=26.912400)
with col2:
    lon = st.number_input("Longitude", format="%.6f", value=75.787300)
with col3:
    st.markdown("### 🌍 Use Current Location")
    if st.button("📡 Get my current location"):
        if JS_GEO_AVAILABLE:
            try:
                loc = get_geolocation()
                coords = loc.get("coords", {}) if loc else {}
                latv, lonv = coords.get("latitude"), coords.get("longitude")
                if latv and lonv:
                    lat, lon = latv, lonv
                    st.session_state["_lat"] = lat
                    st.session_state["_lon"] = lon
                    st.success(f"📍 Location: {lat:.6f}, {lon:.6f}")
                else:
                    st.warning("Permission denied or not supported.")
            except Exception as e:
                st.error(f"Geolocation failed: {e}")
        else:
            st.warning("Install: pip install streamlit-js-eval")

if "_lat" in st.session_state:
    lat = st.session_state["_lat"]
if "_lon" in st.session_state:
    lon = st.session_state["_lon"]

# Build dict from ML label debug list for logging (NEW)
def _ml_probs_from_dbg(ml_dbg):
    return {l: float(p) for (l, p) in (ml_dbg or [])}

# -------------------------
# Text or Voice Search
# -------------------------
st.markdown("---")
st.subheader("2️⃣ Search by Place (Text / Voice - Hindi, Urdu, English)")
active_specialty = None  # will display in UI when set

c1, c2 = st.columns([3, 2])

with c1:
    place_raw = st.text_input("✍️ Type a place or request (e.g., 'दिल्ली', 'cardiology hospital in Jaipur', 'connaught place delhi')", "")
    if st.button("🎯 Use this place/request"):
        if place_raw.strip():
            # Save original utterance (NEW)
            st.session_state["last_query_text"] = place_raw

            # --- ML intent (NEW)
            ml_near, ml_spec, ml_ins_list, ml_find, ml_dbg = _safe_to_intent_fields(place_raw)


            # --- Rule fallback (existing)
            loc_candidate_rb, spec_rb, near_rb, insur_rb = extract_intent(place_raw)

            # --- Merge
            near_me = bool(ml_near or near_rb)
            spec = ml_spec or spec_rb
            insur = (ml_ins_list[0] if ml_ins_list else None) or insur_rb
            active_specialty = spec

            # Persist
            st.session_state["intent_loc"]   = loc_candidate_rb or st.session_state.get("intent_loc")
            st.session_state["intent_spec"]  = spec            or st.session_state.get("intent_spec")
            st.session_state["intent_insur"] = insur           or st.session_state.get("intent_insur")

            # Geocode if we have a place
            loc_candidate = st.session_state.get("intent_loc")
            if loc_candidate and not is_bad_location(loc_candidate):
                place_en = normalize_to_english(loc_candidate)
                lat2, lon2, disp = geocode_city_only(place_en, country_bias="ae,in,pk")
                if lat2:
                    lat, lon = lat2, lon2
                    st.session_state["_lat"] = lat
                    st.session_state["_lon"] = lon
                    st.success(f"📍 {disp} → {lat:.6f}, {lon:.6f}")
                else:
                    new_query = ask_for_clarity(
                        "I couldn't pinpoint that place. Try a nearby landmark or add the city.",
                        lat, lon, last_heard=loc_candidate,
                    )
                    if new_query:
                        place_en2 = normalize_to_english(new_query)
                        lat2, lon2, disp = geocode_city_only(place_en2, country_bias="ae,in,pk")
                        if lat2:
                            lat, lon = lat2, lon2
                            st.session_state["_lat"] = lat
                            st.session_state["_lon"] = lon
                            st.success(f"📍 {disp} → {lat:.6f}, {lon:.6f}")
                        else:
                            st.error(f"Still couldn’t find: {place_en2}")
            elif near_me and not loc_candidate:
                st.info("Using your current location for 'near me' search.")

            # For debug panel
            st.session_state["__ml_dbg"] = ml_dbg
            show_intent_debug(place_raw, st.session_state.get("intent_loc"))

with c2:
    st.caption("🎤 Say something like:")
    st.code(
        "दिल्ली के अस्पताल\ncardiology hospital in Jaipur near me\nکراچی کے قریب ہسپتال\njaipur airport ke pass",
        language="text"
    )

    audio = mic_recorder(
        start_prompt="🎙 Start Recording",
        stop_prompt="⏹ Stop",
        just_once=False,
        use_container_width=True,
        format="wav",
        key="mic",
    )

    if audio and "bytes" in audio and audio["bytes"]:
        text = transcribe_multilingual(audio["bytes"])
        if text:
            st.success(f"You said: **{text}**")

            # Save original utterance (NEW)
            st.session_state["last_query_text"] = text

            # --- ML intent (NEW)
            ml_near, ml_spec, ml_ins_list, ml_find, ml_dbg = _safe_to_intent_fields(text)


            # --- Rule fallback (existing)
            loc_candidate_rb, spec_rb, near_rb, insur_rb = extract_intent(text)

            # --- Merge
            near_me = bool(ml_near or near_rb)
            spec = ml_spec or spec_rb
            insur = (ml_ins_list[0] if ml_ins_list else None) or insur_rb
            active_specialty = spec

            # Persist for "Find Nearby"
            st.session_state["intent_loc"]   = loc_candidate_rb or st.session_state.get("intent_loc")
            st.session_state["intent_spec"]  = spec             or st.session_state.get("intent_spec")
            st.session_state["intent_insur"] = insur            or st.session_state.get("intent_insur")

            # UI hints
            if st.session_state["intent_spec"]:
                st.info(f"🔎 Specialty detected: **{st.session_state['intent_spec'].title()}**")
            if near_me and not st.session_state.get("intent_loc"):
                st.info("Using your current location for 'near me' search.")

            # Geocode if we have a place
            loc_candidate = st.session_state.get("intent_loc")
            if loc_candidate:
                place_en = normalize_to_english(loc_candidate)
                lat2, lon2, disp, tried = geocode_try_variants(place_en)
                if lat2:
                    lat, lon = lat2, lon2
                    st.session_state["_lat"] = lat
                    st.session_state["_lon"] = lon
                    st.success(f"📍 {disp} → {lat:.6f}, {lon:.6f}  (query: {tried})")
                else:
                    new_query = ask_for_clarity(
                        "I couldn't pinpoint that place. Try a nearby landmark or add the city.",
                        lat, lon, last_heard=loc_candidate,
                    )
                    if new_query:
                        place_en2 = normalize_to_english(new_query)
                        lat2, lon2, disp, tried = geocode_try_variants(place_en2)
                        if lat2:
                            lat, lon = lat2, lon2
                            st.session_state["_lat"] = lat
                            st.session_state["_lon"] = lon
                            st.success(f"📍 {disp} → {lat:.6f}, {lon:.6f}  (query: {tried})")
                        else:
                            st.error(f"Still couldn’t find: {place_en2}")
            else:
                # Ask again if no place detected
                new_query = ask_for_clarity(
                    "I couldn't detect a location. Could you be more specific?",
                    lat, lon, last_heard=text,
                )
                if new_query:
                    place_en = normalize_to_english(new_query)
                    lat2, lon2, disp = geocode_city_only(place_en, country_bias="ae,in,pk")
                    if lat2:
                        lat, lon = lat2, lon2
                        st.session_state["_lat"] = lat
                        st.session_state["_lon"] = lon
                        st.success(f"📍 {disp} → {lat:.6f}, {lon:.6f}")
                    else:
                        st.error(f"Still couldn’t find: {place_en}")

            # For debug panel
            st.session_state["__ml_dbg"] = ml_dbg
            show_intent_debug(text, st.session_state.get("intent_loc"))

# Specialty chip
if st.session_state.get("intent_spec"):
    st.info(f"🔎 Specialty filter ON: **{st.session_state['intent_spec'].title()}**")
    _dbg = st.session_state.get("__spec_dbg")
    if _dbg and _dbg.get("score"):
        st.caption(f"Confidence: {_dbg['score']} (matched: {_dbg.get('alias')})")

# Insurance chip
if st.session_state.get("intent_insur"):
    st.info(f"🛡️ Insurance filter ON: **{st.session_state['intent_insur'].title()}**")
    _insdbg = st.session_state.get("__ins_dbg")
    if _insdbg and _insdbg.get("score"):
        st.caption(f"Insurance confidence: {_insdbg['score']} (matched: {_insdbg.get('alias')})")

# -------------------------
# 3️⃣ Query Nearby (array-aware filtering + optional specialty)
# -------------------------
st.markdown("---")
st.subheader("3️⃣ Find Nearby Places")

def query_with_auto_radius(
    dsn, user_lat, user_lon, radius_km, limit_n,
    use_postgis=True, only_hospitals=False, specialty: str | None = None, insurance: str | None = None,
    target_count: int = 10, max_radius: float = 50.0, expand_factor: float = 1.8
):
    """
    Try radius; if results < target_count, expand up to max_radius.
    Returns (df, used_radius_km).
    """
    r = float(radius_km)
    for _ in range(6):  # safety cap on expansions
        if use_postgis:
            df = query_postgis(dsn, user_lat, user_lon, r, limit_n, only_hospitals, specialty, insurance)
        else:
            df = query_haversine(dsn, user_lat, user_lon, r, limit_n, only_hospitals, specialty, insurance)

        if not df.empty and len(df) >= min(target_count, limit_n):
            return df, r
        if r >= max_radius:
            return df, r
        r = min(max_radius, round(r * expand_factor, 2))
    return df, r

def query_postgis(dsn, user_lat, user_lon, radius_km, limit_n, only_hospitals=False, specialty: str | None = None, insurance: str | None = None):
    """
    PostGIS path. Filters:
      - if only_hospitals True -> name ILIKE '%hospital%'
      - if specialty provided -> EXISTS in UNNEST(specialties) ILIKE '%spec%' OR name ILIKE '%spec%'
    Returns columns including specialties & insurances when present.
    """
    radius_m = radius_km * 1000.0
    sql = """
    SELECT
        p.id, p.name, p.lat, p.lon, p.address, p.city,
        p.specialties, p.insurances,
        ST_Distance(p.geog, ST_SetSRID(ST_MakePoint(%s, %s), 4326)::geography) / 1000.0 AS distance_km
    FROM hospital p
    WHERE ST_DWithin(p.geog, ST_SetSRID(ST_MakePoint(%s, %s), 4326)::geography, %s)
    """
    params = [user_lon, user_lat, user_lon, user_lat, radius_m]

    if only_hospitals:
        sql += " AND p.name ILIKE %s"
        params.append("%hospital%")

    if specialty:
        spec_clean = specialty.strip().lower()
        sql += """
        AND (
            EXISTS (
                SELECT 1
                FROM unnest(p.specialties) s
                WHERE LOWER(TRIM(s)) = %s
                   OR LOWER(s) ILIKE %s
            )
            OR LOWER(p.name) ILIKE %s
        )
        """
        params.extend([spec_clean, f"%{spec_clean}%", f"%{spec_clean}%"])
        
    if insurance:
        ins_clean = insurance.strip().lower()
        sql += """
        AND EXISTS (
            SELECT 1
            FROM unnest(COALESCE(p.insurances, ARRAY[]::text[])) i
            WHERE LOWER(TRIM(i)) = %s OR LOWER(i) ILIKE %s
        )
        """
        params.extend([ins_clean, f"%{ins_clean}%"])

    sql += " ORDER BY distance_km LIMIT %s;"
    params.append(limit_n)

    with connect(dsn) as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(sql, tuple(params))
        return pd.DataFrame(cur.fetchall())

def query_haversine(dsn, user_lat, user_lon, radius_km, limit_n, only_hospitals=False, specialty: str | None = None, insurance: str | None = None):
    """
    Haversine path (no PostGIS). Uses a bounding box prefilter and array-aware filters.
    """
    R = 6371.0
    lat_delta = radius_km / 111.0
    lon_delta = radius_km / (111.0 * max(0.000001, math.cos(math.radians(user_lat))))
    min_lat, max_lat = user_lat - lat_delta, user_lat + lat_delta
    min_lon, max_lon = user_lon - lon_delta, user_lon + lon_delta

    where_parts = ["p.lat BETWEEN %s AND %s", "p.lon BETWEEN %s AND %s"]
    cte_params = [min_lat, max_lat, min_lon, max_lon]

    if only_hospitals:
        where_parts.append("p.name ILIKE %s")
        cte_params.append("%hospital%")

    if specialty:
        spec_clean = specialty.strip().lower()
        where_parts.append("""
            (
              EXISTS (
                  SELECT 1
                  FROM unnest(p.specialties) s
                  WHERE LOWER(TRIM(s)) = %s
                     OR LOWER(s) ILIKE %s
              )
              OR LOWER(p.name) ILIKE %s
            )
        """)
        cte_params.extend([spec_clean, f"%{spec_clean}%", f"%{spec_clean}%"])
        
    if insurance:
        ins_clean = insurance.strip().lower()
        where_parts.append("""
            EXISTS (
                SELECT 1
                FROM unnest(COALESCE(p.insurances, ARRAY[]::text[])) i
                WHERE LOWER(TRIM(i)) = %s OR LOWER(i) ILIKE %s
            )
        """)
        cte_params.extend([ins_clean, f"%{ins_clean}%"])

    cte_where = " AND ".join(where_parts)

    sql = f"""
    WITH c AS (
        SELECT p.id, p.name, p.lat, p.lon, p.specialties, p.insurances
        FROM hospital p
        WHERE {cte_where}
    ),
    d AS (
        SELECT id, name, lat, lon, specialties, insurances,
               ({R} * 2 * ASIN(SQRT(
                    POWER(SIN(RADIANS((lat - %s)/2)),2) +
                    COS(RADIANS(%s))*COS(RADIANS(lat))*POWER(SIN(RADIANS((lon - %s)/2)),2)
               ))) AS distance_km
        FROM c
    )
    SELECT * FROM d
    WHERE distance_km <= %s
    ORDER BY distance_km
    LIMIT %s;
    """
    params = cte_params + [user_lat, user_lat, user_lon, radius_km, limit_n]
    with connect(dsn) as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(sql, tuple(params))
        return pd.DataFrame(cur.fetchall())

if st.button("🔍 Find Nearby"):
    try:
        # pull persisted intent
        loc_candidate = st.session_state.get("intent_loc")
        active_specialty = st.session_state.get("intent_spec")
        active_insurance = st.session_state.get("intent_insur")

        # normalize
        if active_specialty:
            active_specialty = active_specialty.strip().lower()
        if active_insurance:
            active_insurance = active_insurance.strip().lower()

        hospital_flag = only_hospitals or bool(active_specialty) or bool(active_insurance)

        # DEBUG
        st.write({"debug_spec": active_specialty, "debug_loc": loc_candidate})

        tag_parts = []
        if active_specialty: tag_parts.append(f"{active_specialty.title()} hospitals")
        if active_insurance: tag_parts.append(f"accepting {active_insurance.title()}")
        human_tag = " ".join(tag_parts) if tag_parts else "hospitals"

        if loc_candidate:
            st.info(f"🔍 Searching for {human_tag} in {loc_candidate}...")
        else:
            st.info(f"🔍 Searching for {human_tag} near your current location...")

        # main query with auto-radius
        df, used_radius = query_with_auto_radius(
            db_dsn, lat, lon, radius_km, limit,
            use_postgis=use_postgis,
            only_hospitals=hospital_flag,
            specialty=active_specialty,
            insurance=active_insurance,
            target_count=max(6, min(12, limit // 2)),
            max_radius=50.0,
            expand_factor=1.8
        )

        if used_radius > radius_km:
            st.info(f"🔁 Auto-expanded search radius to {used_radius:.1f} km to find enough results.")

        # fallback: direct city filter (strict specialty/insurance match)
        if (df is None or df.empty) and loc_candidate:
            with connect(db_dsn) as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
                sql = """
                SELECT id, name, address, city, lat, lon, specialties, insurances
                FROM hospital
                WHERE city ILIKE %s
                """
                params = [f"%{loc_candidate}%"]
                if active_specialty:
                    sql += """
                    AND (
                        EXISTS (
                            SELECT 1
                            FROM unnest(COALESCE(specialties, ARRAY[]::text[])) s
                            WHERE LOWER(TRIM(s)) = %s
                               OR LOWER(s) ILIKE %s
                        )
                        OR LOWER(name) ILIKE %s
                    )
                    """
                    params.extend([active_specialty, f"%{active_specialty}%", f"%{active_specialty}%"])
                if active_insurance:
                    sql += """
                    AND EXISTS (
                        SELECT 1
                        FROM unnest(COALESCE(insurances, ARRAY[]::text[])) i
                        WHERE LOWER(TRIM(i)) = %s OR LOWER(i) ILIKE %s
                    )
                    """
                    params.extend([active_insurance, f"%{active_insurance}%"])

                sql += " ORDER BY name LIMIT %s;"
                params.append(limit)
                cur.execute(sql, tuple(params))
                df = pd.DataFrame(cur.fetchall())

        if df is None or df.empty:
            if hospital_flag:
                msg = f"No {active_specialty + ' ' if active_specialty else ''}hospitals match in this radius."
                st.warning(msg)
            else:
                st.warning("No results found in this radius.")

            colA, colB = st.columns(2)
            with colA:
                wider = st.button(f"🔎 Expand radius to {min(radius_km*2, 50)} km")
            with colB:
                refine = st.button("📍 Refine location")

            if wider:
                df2 = (
                    query_postgis(db_dsn, lat, lon, min(radius_km*2, 50), limit, hospital_flag, active_specialty, active_insurance)
                    if use_postgis
                    else query_haversine(db_dsn, lat, lon, min(radius_km*2, 50), limit, hospital_flag, active_specialty, active_insurance)
                )
                if df2.empty:
                    st.info("Still nothing found.")
                else:
                    st.success(f"Found {len(df2)} places after expanding.")
                    df = df2

            if (df is None or df.empty) and refine:
                new_query = ask_for_clarity(
                    "No places found here. Pick a nearby landmark or a different area.",
                    lat, lon, last_heard=None,
                )
                if new_query:
                    place_en = normalize_to_english(new_query)
                    lat2, lon2, disp, tried = geocode_try_variants(place_en)
                    if lat2:
                        lat, lon = lat2, lon2
                        st.session_state["_lat"] = lat; st.session_state["_lon"] = lon
                        st.success(f"📍 {disp} → {lat:.6f}, {lon:.6f}  (query: {tried})")
                    else:
                        st.error(f"Still couldn’t find: {place_en}")
        else:
            tag_parts = []
            if active_specialty: tag_parts.append(f"{active_specialty.title()} hospitals")
            if active_insurance: tag_parts.append(f"accepting {active_insurance.title()}")
            human_tag = " ".join(tag_parts) if tag_parts else "hospitals"
            st.success(f"Found {len(df)} {human_tag} within {radius_km} km.")

            # ---------- DISPLAY with CHIP RENDERING ----------
            df_disp = df.copy()
            df_disp["distance_km"] = df_disp["distance_km"].astype(float).round(3)

            spec_col = "specialties" if "specialties" in df_disp.columns else ("specialities" if "specialities" in df_disp.columns else None)
            ins_col = "insurances" if "insurances" in df_disp.columns else None

            def _fmt_chips(val, color="#1f6feb"):
                """Render list or comma text as HTML chips."""
                if isinstance(val, list):
                    items = val
                elif isinstance(val, str):
                    if val.startswith("{") and val.endswith("}"):
                        items = [x.strip() for x in val[1:-1].split(",") if x.strip()]
                    else:
                        items = [x.strip() for x in val.split(",") if x.strip()]
                else:
                    items = []
                if not items:
                    return "—"
                return " ".join([
                    f"<span style='background-color:{color};padding:2px 8px;border-radius:10px;color:white;font-size:0.8rem;margin:2px;display:inline-block'>{x}</span>"
                    for x in items
                ])

            if spec_col:
                df_disp[spec_col] = df_disp[spec_col].apply(lambda v: _fmt_chips(v, "#1f6feb"))
            if ins_col:
                df_disp[ins_col] = df_disp[ins_col].apply(lambda v: _fmt_chips(v, "#16a34a"))

            df_disp["map"] = df_disp.apply(
                lambda r: f'<a href="{build_map_url(float(r["lat"]), float(r["lon"]), str(r.get("name", "")), map_provider)}" '
                          f'target="_blank" rel="noopener" style="color:#58a6ff;font-weight:600;text-decoration:none;">Open map</a>',
                axis=1,
            )

            cols = ["id", "name", "address", "city", "lat", "lon", "distance_km"]
            if spec_col: cols.insert(2, spec_col)
            if ins_col: cols.insert(3 if spec_col else 2, ins_col)
            cols.append("map")
            cols = [c for c in cols if c in df_disp.columns]

            st.markdown("### 🏥 Nearby Results")
            st.write(
                df_disp[cols].to_html(escape=False, index=False),
                unsafe_allow_html=True,
            )
            speak_results(df_disp, spec_col)

            st.map(df_disp.rename(columns={"lat": "latitude", "lon": "longitude"}))

        # === USAGE LOGGING (NEW - step 6) ===
        try:
            ml_dbg = st.session_state.get("__ml_dbg") or []
            log_usage(
                text=str(st.session_state.get("last_query_text") or st.session_state.get("intent_loc") or ""),
                ml_labels=ml_dbg,
                ml_probs_dict=_ml_probs_from_dbg(ml_dbg),
                final_near_me=bool(not st.session_state.get("intent_loc")),  # heuristic if no explicit near_me flag
                final_specialty=st.session_state.get("intent_spec"),
                final_insurance=st.session_state.get("intent_insur"),
                loc_detected=st.session_state.get("intent_loc"),
                city_geocoded=_reverse_city(lat, lon),
                query_success=bool(df is not None and not df.empty),
                n_results=(0 if df is None else int(len(df))),
                session_id=st.session_state.get("_sid"),
            )
        except Exception as _e:
            st.warning(f"Logging failed: {_e}")

    except Exception as e:
        st.error(f"Query failed: {e}")
