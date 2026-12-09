"""
SmartCrop AI - Smart Chat (SmartCrop GPT) Engine
Multilingual text and voice assistant for farmers.
Implements Rasa-style TF-IDF + Logistic Regression intent classification,
hybrid word/char TF-IDF + entity retrieval over KCC Q&A and structured agronomic
knowledge bases, live routing to weather/market/irrigation ML services,
bidirectional translation across 22 Indian languages + English, and TTS audio.
"""

import os
import io
import re
import json
import base64
import joblib
import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.schemas.features import (
    MarketForecastRequest,
    SmartChatRequest,
    SmartChatResponse,
    SmartIrrigationRequest,
)
from app.i18n.translator import translate_text, translate_to_english

BASE_DIR = Path(__file__).resolve().parents[3]
MODELS_DIR = BASE_DIR / "models"

_CHAT_BUNDLE = None
_KB_ENTRIES: List[Dict[str, Any]] = []
_KB_WORD_VEC: Optional[TfidfVectorizer] = None
_KB_WORD_MATRIX = None
_KB_CHAR_VEC: Optional[TfidfVectorizer] = None
_KB_CHAR_MATRIX = None

_COMMODITY_ALIASES = {
    "wheat": "Wheat",
    "rice": "Rice",
    "paddy": "Rice",
    "onion": "Onion",
    "tomato": "Tomato",
    "potato": "Potato",
    "cotton": "Cotton",
    "maize": "Maize",
    "corn": "Maize",
    "soybean": "Soybean",
    "soya": "Soybean",
}

_CITY_ALIASES = {
    "pune": "Pune",
    "mumbai": "Mumbai",
    "ludhiana": "Ludhiana",
    "punjab": "Ludhiana",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "karnataka": "Bengaluru",
    "nagpur": "Nagpur",
    "hyderabad": "Hyderabad",
    "telangana": "Hyderabad",
    "maharashtra": "Pune",
}

_CROP_ALIASES = {
    "rice": ["rice", "paddy"],
    "maize": ["maize", "corn"],
    "chickpea": ["chickpea", "chana", "gram"],
    "kidneybeans": ["kidneybeans", "kidney bean", "rajma"],
    "pigeonpeas": ["pigeonpeas", "pigeon pea", "arhar", "tur"],
    "mungbean": ["mungbean", "moong", "green gram"],
    "blackgram": ["blackgram", "black gram", "urad"],
}

_IRRIGATION_CROPS = {"tomato", "wheat", "rice", "paddy", "maize", "corn", "cotton", "potato"}

_STOPWORDS = {
    "a", "an", "and", "are", "at", "best", "can", "do", "for", "from", "how",
    "i", "in", "is", "it", "me", "my", "of", "on", "or", "should", "the",
    "this", "to", "what", "when", "where", "which", "with",
}

_DEFAULT_FERTILIZER_RULES = {
    "Urea": {
        "rate": "45 to 55 kg/acre (1 bag of 45kg neem-coated urea)",
        "timing": "Apply 50% as basal and remaining in two equal splits at active tillering and panicle initiation.",
        "reasoning": "Provides 46% readily assimilable nitrogen for vegetative growth.",
    },
    "DAP": {
        "rate": "50 kg/acre (1 bag of Di-Ammonium Phosphate)",
        "timing": "Drill 100% as basal application at sowing/planting near root zone.",
        "reasoning": "Delivers 18% Nitrogen and 46% Phosphorus (P2O5) for vigorous early root development.",
    },
    "10-26-26": {
        "rate": "50 to 75 kg/acre",
        "timing": "Apply as basal dressing during final land preparation.",
        "reasoning": "High Potassium and Phosphorus with low Nitrogen for grain filling and disease hardening.",
    },
    "17-17-17": {
        "rate": "60 kg/acre",
        "timing": "Split into two equal doses: basal and 30 days after sowing.",
        "reasoning": "Balanced macro-nutrient supply across N, P, and K.",
    },
    "28-28": {
        "rate": "50 kg/acre",
        "timing": "Apply at early vegetative and branching/tillering stage.",
        "reasoning": "High Nitrogen and Phosphorus for rapid leaf area expansion and root architecture.",
    },
    "14-35-14": {
        "rate": "50 kg/acre",
        "timing": "Apply basal dose at planting time.",
        "reasoning": "Phosphorus-dominant complex fertilizer boosting blossom initiation and legume nodulation.",
    },
    "20-20": {
        "rate": "50 kg/acre (Ammonium Phosphate Sulphate)",
        "timing": "Apply at basal or top-dressing.",
        "reasoning": "Supplies 20% Nitrogen, 20% Phosphorus, and 13% Sulphur for chlorophyll and oil synthesis.",
    },
}


def _normalize_token(token: str) -> str:
    """Applies lightweight plural normalization for English agricultural terms."""
    irregular = {
        "tomatoes": "tomato",
        "potatoes": "potato",
        "leaves": "leaf",
        "berries": "berry",
        "chillies": "chilli",
    }
    if token in irregular:
        return irregular[token]
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def _normalize_text(text: str) -> str:
    """Lowercases and normalizes tokens while preserving N-P-K formula hyphens."""
    cleaned = re.sub(r"[^a-z0-9\s\-]", " ", text.lower())
    tokens = [_normalize_token(tok) for tok in cleaned.split() if tok]
    return " ".join(tokens)


def _load_json_model_file(filename: str) -> Dict[str, Any]:
    """Loads a JSON knowledge file from the models directory if present."""
    path = MODELS_DIR / filename
    if not path.exists():
        path = Path("models") / filename
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _build_knowledge_base(bundle: Dict[str, Any]) -> None:
    """Builds the unified searchable agronomic knowledge base and TF-IDF indexes."""
    global _KB_ENTRIES, _KB_WORD_VEC, _KB_WORD_MATRIX, _KB_CHAR_VEC, _KB_CHAR_MATRIX

    entries: List[Dict[str, Any]] = []

    # 1. KCC FAQ corpus from trained chat bundle
    for item in bundle.get("kcc_corpus", []):
        query = item.get("query", "")
        resp = item.get("response", "")
        if not resp:
            continue
        norm_q = _normalize_text(query)
        entries.append({
            "intent": item.get("intent", "general_farming"),
            "search_text": _normalize_text(f"{query} {resp}"),
            "response": resp,
            "keywords": {tok for tok in norm_q.split() if tok not in _STOPWORDS},
            "source": "kcc",
        })

    # 2. Structured crop knowledge (22 crops)
    for crop_key, info in _load_json_model_file("crop_knowledge.json").items():
        aliases = _CROP_ALIASES.get(crop_key.lower(), [crop_key.lower()])
        season = info.get("season", "")
        tips = info.get("planting_tips", "")
        soil = info.get("soil_requirement", "")
        resp = f"{crop_key.title()} ({season}): {tips} Soil requirement: {soil}".strip()
        search_q = f"how to grow plant sow {crop_key} {' '.join(aliases)} season soil tips {season} {tips} {soil}"
        entries.append({
            "intent": "crop_calendar",
            "search_text": _normalize_text(search_q),
            "response": resp,
            "keywords": {_normalize_token(a) for alias in aliases for a in alias.split()},
            "source": "crop_knowledge",
        })

    # 3. Disease knowledge (8 foliar classes)
    for dis_key, info in _load_json_model_file("disease_knowledge.json").items():
        if dis_key.lower() == "healthy_leaf":
            continue
        display = info.get("display_name", dis_key.replace("_", " "))
        chem = info.get("chemical_treatment", "")
        org = info.get("organic_treatment", "")
        prev = info.get("preventive_measures", "")
        desc = info.get("description", "")
        sev = info.get("severity", "Moderate")
        resp = f"{display} (Severity: {sev}): {chem} Organic option: {org} Prevention: {prev}"
        key_words = {_normalize_token(w) for w in dis_key.lower().replace("_", " ").split()}
        if "corn" in key_words:
            key_words.add("maize")
        search_q = f"disease cure treatment spray {dis_key.replace('_', ' ')} {display} {desc} {chem} {org}"
        entries.append({
            "intent": "disease_treatment",
            "search_text": _normalize_text(search_q),
            "response": resp,
            "keywords": key_words,
            "source": "disease_knowledge",
        })

    # 4. Pest & weed knowledge (8 pests/weeds)
    generic_pw = {
        "pest", "weed", "american", "silverleaf", "wild", "purple", "spiny",
        "fall", "swarming", "congress", "carrot", "grass", "plant", "louse",
    }
    for pw_key, info in _load_json_model_file("pest_weed_lookup.json").items():
        name = info.get("name", pw_key.replace("_", " "))
        sci = info.get("scientific_name", "")
        symptoms = info.get("damage_symptoms", "")
        controls = " ".join(info.get("control_methods", [])[:2])
        resp = f"{name} ({sci}) — {symptoms} Control: {controls}"
        raw_kw = f"{pw_key.replace('_', ' ')} {name}".lower()
        key_words = {
            _normalize_token(w)
            for w in re.findall(r"[a-z0-9]+", raw_kw)
            if len(w) > 2 and w not in generic_pw
        }
        search_q = f"pest weed insect control {raw_kw} {sci} {symptoms} {controls}"
        entries.append({
            "intent": "pest_control",
            "search_text": _normalize_text(search_q),
            "response": resp,
            "keywords": key_words,
            "source": "pest_weed_lookup",
        })

    # 5. Botanical plant species (10 species)
    for sp_key, info in _load_json_model_file("species_info.json").items():
        common = info.get("common_name", sp_key)
        sci = info.get("scientific_name", "")
        family = info.get("family", "")
        desc = info.get("description", "")
        resp = f"{common} ({sci}, family {family}): {desc}"
        key_words = {_normalize_token(w) for w in f"{sp_key} {common}".lower().split() if len(w) > 2}
        search_q = f"plant flower species identify {sp_key} {common} {sci} {family} {desc}"
        entries.append({
            "intent": "general_farming",
            "search_text": _normalize_text(search_q),
            "response": resp,
            "keywords": key_words,
            "source": "species_info",
        })

    # 6. Fertilizer rules (from fertilizer_model.pkl or defaults)
    fert_rules = dict(_DEFAULT_FERTILIZER_RULES)
    fert_path = MODELS_DIR / "fertilizer_model.pkl"
    if not fert_path.exists():
        fert_path = Path("models") / "fertilizer_model.pkl"
    if fert_path.exists():
        try:
            fert_bundle = joblib.load(fert_path)
            fert_rules.update(fert_bundle.get("fertilizer_rules", {}))
        except Exception:
            pass

    for fert_name, rule in fert_rules.items():
        rate = rule.get("rate", "")
        timing = rule.get("timing", "")
        reasoning = rule.get("reasoning", "")
        resp = f"{fert_name}: Recommended rate is {rate}. Timing: {timing} {reasoning}".strip()
        search_q = f"fertilizer dose application {fert_name} {rate} {timing} {reasoning}"
        entries.append({
            "intent": "fertilizer_advice",
            "search_text": _normalize_text(search_q),
            "response": resp,
            "keywords": {_normalize_token(fert_name.lower())},
            "source": "fertilizer_rules",
        })

    _KB_ENTRIES = entries
    corpus_texts = [e["search_text"] for e in entries]
    if corpus_texts:
        _KB_WORD_VEC = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, stop_words="english")
        _KB_WORD_MATRIX = _KB_WORD_VEC.fit_transform(corpus_texts)
        _KB_CHAR_VEC = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
        _KB_CHAR_MATRIX = _KB_CHAR_VEC.fit_transform(corpus_texts)


def _load_chat_model():
    global _CHAT_BUNDLE
    if _CHAT_BUNDLE is None:
        model_path = MODELS_DIR / "smart_chat_intent_model.pkl"
        if not model_path.exists():
            model_path = Path("models") / "smart_chat_intent_model.pkl"
        if model_path.exists():
            _CHAT_BUNDLE = joblib.load(model_path)
            _build_knowledge_base(_CHAT_BUNDLE)
        else:
            raise RuntimeError(f"Chat model artifact not found at {model_path}.")


def _resolve_intent(query_en: str, ml_intent: str) -> str:
    """Combines ML intent prediction with domain keyword signals for small-sample robustness."""
    q = query_en.lower().strip()
    tokens = set(re.findall(r"[a-z0-9\-]+", q))
    domain_tokens = {
        "crop", "plant", "rice", "paddy", "wheat", "tomato", "potato", "onion",
        "cotton", "maize", "corn", "price", "rate", "mandi", "weather", "rain",
        "pest", "weed", "disease", "blight", "fertilizer", "urea", "dap", "irrigat",
    }

    greeting_terms = {
        "hi", "hii", "hiii", "hey", "heyy", "hello", "hlo", "hola", "namaste",
        "namaskar", "greetings", "morning", "afternoon", "evening",
    }
    smalltalk_phrases = ("how are you", "who are you", "what can you do", "help me")
    is_elongated_greeting = any(re.fullmatch(r"(?:hi+|hey+|hel+o+)", t) for t in tokens)
    if not (tokens & domain_tokens) and (
        (tokens & greeting_terms and len(tokens) <= 5)
        or (is_elongated_greeting and len(tokens) <= 5)
        or any(p in q for p in smalltalk_phrases)
        or q in {"help", "thanks", "thank you", "ok", "okay", "bye"}
    ):
        return "greeting"
    if any(k in q for k in ("price", "rate", "mandi", "quintal")):
        return "market_price"
    if any(k in q for k in ("weather", "rain", "rainfall", "forecast", "humidity", "temperature")) and "soil" not in q:
        return "weather_query"
    if any(k in q for k in ("blight", "scab", "rust", "blast", "fungicide", "mildew", "leaf spot", "bacterial", "disease", "symptom")):
        return "disease_treatment"
    if any(k in q for k in ("aphid", "armyworm", "bollworm", "whitefly", "parthenium", "lantana", "nutgrass", "nutsedge", "motha", "amaranthus", "pigweed", "weed", "pest", "caterpillar")):
        return "pest_control"
    if any(k in q for k in ("fertilizer", "urea", "dap", "npk", "potash", "14-35-14", "17-17-17", "10-26-26", "28-28", "20-20")):
        return "fertilizer_advice"
    if any(k in q for k in ("irrigat", "watering", "water requirement", "drip", "soil moisture")):
        return "irrigation_advice"
    if any(k in q for k in ("when to plant", "when should i plant", "when to sow", "transplant", "sowing", "planting season")):
        return "crop_calendar"
    if any(k in q for k in ("flower", "botanical", "scientific name", "species")) or (
        tokens & {"marigold", "rose", "sunflower", "daisy", "tulip", "dandelion", "lotus", "jasmine", "hibiscus", "lavender"}
    ):
        return "general_farming"
    return ml_intent


def _try_market_answer(query_en: str) -> Optional[str]:
    """Routes commodity price queries to the trained Holt-Winters market forecast service."""
    norm_tokens = set(_normalize_text(query_en).split())
    matched_commodity = None
    for alias, comm in _COMMODITY_ALIASES.items():
        if alias in norm_tokens:
            matched_commodity = comm
            break

    if not matched_commodity:
        return None

    try:
        from app.ml.services.market_service import forecast_market_trend

        forecast = forecast_market_trend(MarketForecastRequest(crop=matched_commodity))
        top_mandi = forecast.best_mandis[0] if forecast.best_mandis else None
        projected = forecast.forecast_6month[-1].price if forecast.forecast_6month else forecast.current_price
        mandi_note = (
            f" Best mandi: {top_mandi.mandi} ({top_mandi.state}) at ₹{top_mandi.modal_price:,.0f}/qtl "
            f"(net ₹{top_mandi.net_price:,.0f}/qtl after transport)."
            if top_mandi
            else ""
        )
        return (
            f"{forecast.crop} current modal market price is ₹{forecast.current_price:,.0f} per quintal "
            f"({forecast.trend}; 6-month projection ₹{projected:,.0f}/qtl).{mandi_note}"
        )
    except Exception:
        return None


def _try_weather_answer(query_en: str) -> Optional[str]:
    """Routes weather queries to the weather forecasting service."""
    q_lower = query_en.lower()
    city = None
    for alias, target_city in _CITY_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", q_lower):
            city = target_city
            break

    if city is None:
        m = re.search(r"\b(?:in|for|at)\s+([a-zA-Z]{3,20})\b", query_en)
        if m and m.group(1).lower() not in {"this", "today", "tomorrow", "week", "area", "farm"}:
            city = m.group(1).title()
        else:
            city = "Pune"

    try:
        from app.ml.services.weather_service import get_weather_forecast

        w = get_weather_forecast(city)
        return (
            f"Weather in {w['city']}: {w['condition']}, {w['current_temp']}°C, "
            f"humidity {w['humidity']}%, wind {w['wind_kmh']} km/h, and {w['rainfall_prob']}% rain chance. "
            f"Check the Weather page for the full 7-day forecast."
        )
    except Exception:
        return None


def _try_irrigation_answer(query_en: str) -> Optional[str]:
    """Routes irrigation queries with soil moisture readings to FAO-56 smart irrigation."""
    norm_tokens = set(_normalize_text(query_en).split())
    crop = next((c for c in _IRRIGATION_CROPS if c in norm_tokens), None)
    moist_match = re.search(r"(\d{1,3}(?:\.\d+)?)\s*%", query_en)
    if not moist_match:
        moist_match = re.search(r"moisture\s*(?:is|at|of|=)?\s*(\d{1,3}(?:\.\d+)?)", query_en.lower())

    if crop and moist_match:
        try:
            from app.ml.services.irrigation_service import schedule_irrigation

            moisture_val = min(100.0, max(0.0, float(moist_match.group(1))))
            crop_arg = "Rice" if crop == "paddy" else ("Maize" if crop == "corn" else crop.title())
            res = schedule_irrigation(SmartIrrigationRequest(crop=crop_arg, soil_moisture=moisture_val))
            return f"{res.recommendation} ({res.duration_minutes} min). {res.reasoning}"
        except Exception:
            pass
    return None


def _retrieve_from_kb(query_en: str, resolved_intent: str) -> Optional[str]:
    """Retrieves the highest-scoring agronomic answer using hybrid TF-IDF and entity matching."""
    if not _KB_ENTRIES or _KB_WORD_VEC is None or _KB_CHAR_VEC is None:
        return None

    norm_query = _normalize_text(query_en)
    if not norm_query:
        return None

    query_tokens = set(norm_query.split())
    word_sims = cosine_similarity(_KB_WORD_VEC.transform([norm_query]), _KB_WORD_MATRIX)[0]
    char_sims = cosine_similarity(_KB_CHAR_VEC.transform([norm_query]), _KB_CHAR_MATRIX)[0]

    best_score = -1.0
    best_response = None

    for idx, entry in enumerate(_KB_ENTRIES):
        base_sim = 0.65 * float(word_sims[idx]) + 0.35 * float(char_sims[idx])

        kw = entry["keywords"]
        overlap_count = len(query_tokens & kw)
        entity_bonus = 0.0
        if kw and overlap_count > 0:
            coverage = overlap_count / max(1, len(kw))
            entity_bonus = 0.12 * overlap_count + 0.15 * coverage

        intent_bonus = 0.25 if entry["intent"] == resolved_intent else 0.0
        score = base_sim + entity_bonus + intent_bonus

        if score > best_score:
            best_score = score
            best_response = entry["response"]

    if best_score >= 0.20 and best_response:
        return best_response
    return None


def process_chat_message(req: SmartChatRequest) -> SmartChatResponse:
    try:
        _load_chat_model()
    except Exception:
        return SmartChatResponse(
            response_text="Sorry, I'm having trouble connecting to the agricultural brain. Please try again in a moment.",
            intent="error_fallback",
            language=req.language or "en",
        )

    user_query = req.message.strip()
    if not user_query:
        return SmartChatResponse(
            response_text="Please enter or speak your farming question.",
            intent="empty",
            language=req.language or "en",
        )

    lang = req.language or "en"

    # Translate non-English input to English so NLU and KB retrieval work across all 22 languages
    query_en = translate_to_english(user_query, source_lang=lang) if (lang != "en" or not user_query.isascii()) else user_query

    # Step 1: Predict intent and refine with domain signals
    intent_vec = _CHAT_BUNDLE["intent_vectorizer"]
    intent_clf = _CHAT_BUNDLE["intent_classifier"]
    q_vec = intent_vec.transform([query_en])
    ml_intent = str(intent_clf.predict(q_vec)[0])
    intent = _resolve_intent(query_en, ml_intent)

    # Step 2: Route to live ML services or hybrid agronomic knowledge retrieval
    answer_en: Optional[str] = None

    if intent == "greeting":
        answer_en = (
            "Namaste! Welcome to SmartCrop AI. Ask me about crop sowing seasons, plant diseases, "
            "pests and weeds, fertilizer dosages, irrigation scheduling, weather forecasts, or mandi prices."
        )
    elif intent == "market_price":
        answer_en = _try_market_answer(query_en)
    elif intent == "weather_query":
        answer_en = _try_weather_answer(query_en)
    elif intent == "irrigation_advice":
        answer_en = _try_irrigation_answer(query_en)

    if not answer_en:
        answer_en = _retrieve_from_kb(query_en, intent)

    if not answer_en:
        answer_en = (
            "I could not find an exact match for that question. Please mention the crop, disease, pest, "
            "fertilizer, or city name (for example: 'tomato late blight', 'rice market price', "
            "'weather in Pune', or 'wheat fertilizer dose')."
        )

    # Step 3: Translate response to selected language
    final_answer = translate_text(answer_en, target_lang=lang) if lang != "en" else answer_en

    # Step 4: Fast Text-To-Speech (TTS) audio generation if voice is enabled
    audio_b64 = None
    if req.is_voice:
        try:
            import concurrent.futures
            from gtts import gTTS

            tts_lang = lang if lang in ["hi", "bn", "te", "mr", "ta", "gu", "kn", "ml", "ur", "pa"] else "en"

            def _gen_audio():
                tts = gTTS(text=final_answer, lang=tts_lang, slow=False)
                buf = io.BytesIO()
                tts.write_to_fp(buf)
                buf.seek(0)
                return f"data:audio/mp3;base64,{base64.b64encode(buf.read()).decode('utf-8')}"

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(_gen_audio)
                audio_b64 = future.result(timeout=1.2)
        except Exception:
            audio_b64 = None

    return SmartChatResponse(
        response_text=final_answer,
        intent=intent,
        language=lang,
        audio_response_base64=audio_b64,
    )
