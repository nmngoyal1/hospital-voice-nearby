# MIT Voice Nearby Finder (Hindi | Urdu | English)

Multilingual voice-enabled nearby hospital finder with:
- Zero-shot intent (XLM-RoBERTa) + rule fallback
- PostGIS or Haversine distance
- Specialty / Insurance filters
- Clickable map links + TTS audio summary

## Quickstart
```bash
python -m venv .venv
. .venv/Scripts/Activate.ps1
pip install -r requirements.txt
python -m spacy download xx_ent_wiki_sm
streamlit run app.py
