"""
SmartCrop AI - Multi-Language Translation Engine
Supports all 22 Scheduled Indian Languages + English:
Hindi, Bengali, Telugu, Marathi, Tamil, Urdu, Gujarati, Kannada, Malayalam,
Odia, Punjabi, Assamese, Maithili, Santali, Kashmiri, Nepali, Sindhi,
Konkani, Dogri, Manipuri, Bodo, Sanskrit.
Uses cached JSON translation dictionary for zero-latency UI string switching
and dynamic translation with deep-translator for model outputs.
"""

import os
import json
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

I18N_DIR = os.path.dirname(os.path.abspath(__file__))
TRANSLATIONS_FILE = os.path.join(I18N_DIR, "translations.json")

SUPPORTED_LANGUAGES = {
    'en': 'English',
    'hi': 'हिन्दी (Hindi)',
    'bn': 'বাংলা (Bengali)',
    'te': 'తెలుగు (Telugu)',
    'mr': 'मराठी (Marathi)',
    'ta': 'தமிழ் (Tamil)',
    'ur': 'اردو (Urdu)',
    'gu': 'ગુજરાતી (Gujarati)',
    'kn': 'ಕನ್ನಡ (Kannada)',
    'ml': 'മലയാളം (Malayalam)',
    'or': 'ଓଡ଼ିଆ (Odia)',
    'pa': 'ਪੰਜਾਬੀ (Punjabi)',
    'as': 'অসমীয়া (Assamese)',
    'mai': 'मैथिली (Maithili)',
    'sat': 'ᱥᱟᱱᱛᱟᱲᱤ (Santali)',
    'ks': 'کٲشُر (Kashmiri)',
    'ne': 'नेपाली (Nepali)',
    'sd': 'سنڌي (Sindhi)',
    'kok': 'कोंकणी (Konkani)',
    'doi': 'डोगरी (Dogri)',
    'mni': 'মৈতৈলোন্ (Manipuri)',
    'brx': 'बड़ो (Bodo)',
    'sa': 'संस्कृतम् (Sanskrit)'
}

# Cache for dynamic translations
_DYNAMIC_CACHE: Dict[str, Dict[str, str]] = {}

def load_ui_translations() -> Dict[str, Any]:
    if os.path.exists(TRANSLATIONS_FILE):
        try:
            with open(TRANSLATIONS_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error loading translations.json: {e}")
    return {}

_UI_TRANSLATIONS = load_ui_translations()

def get_supported_languages() -> Dict[str, str]:
    """Returns mapping of supported language codes to display names."""
    return SUPPORTED_LANGUAGES

def get_translations_for_lang(lang: str = "en") -> Dict[str, str]:
    """Returns complete UI dictionary for given language."""
    return get_all_strings(lang)

def get_translation(key: str, lang: str = "en", default: str = "") -> str:
    """Returns UI string for the given key and language code."""
    lang_dict = _UI_TRANSLATIONS.get(lang) or _UI_TRANSLATIONS.get("en") or {}
    return lang_dict.get(key, default or key)

def get_all_strings(lang: str = "en") -> Dict[str, str]:
    """Returns complete UI dictionary for given language with English fallback."""
    en_dict = _UI_TRANSLATIONS.get("en", {})
    target_dict = _UI_TRANSLATIONS.get(lang, {})
    merged = dict(en_dict)
    merged.update(target_dict)
    return merged

def translate_text(text: str, target_lang: str = "en") -> str:
    """
    Translates text to target language.
    Checks memory cache first, then attempts deep-translator,
    and falls back safely to original text if offline.
    """
    if not text or target_lang == "en":
        return text

    if target_lang not in _DYNAMIC_CACHE:
        _DYNAMIC_CACHE[target_lang] = {}

    if text in _DYNAMIC_CACHE[target_lang]:
        return _DYNAMIC_CACHE[target_lang][text]

    # Pre-cached quick domain terms
    domain_map = {
        "hi": {
            "Irrigate now": "अभी सिंचाई करें",
            "Wait - Adequate Moisture": "प्रतीक्षा करें - पर्याप्त नमी है",
            "Upward trend": "बढ़ता हुआ रुझान",
            "Downward trend": "गिरता हुआ रुझान",
            "Stable": "स्थिर",
            "Excellent Vigour - Highly Vigorous & Disease-Free": "उत्कृष्ट स्वास्थ्य - रोगमुक्त एवं स्वस्थ फसल",
            "Moderate Health - Mild Moisture or Micro-nutrient Stress": "मध्यम स्वास्थ्य - हल्की नमी या सूक्ष्म पोषक तत्वों की कमी",
            "Stressed / Foliar Pathology Detected": "तनावग्रस्त / पत्तियों में बीमारी के लक्षण"
        },
        "te": {
            "Irrigate now": "ఇప్పుడే నీరు పెట్టండి",
            "Wait - Adequate Moisture": "వేచి ఉండండి - తగినంత తేమ ఉంది",
            "Upward trend": "పెరుగుతున్న ధోరణి",
            "Downward trend": "తగ్గుతున్న ధోరణి",
            "Stable": "స్థిరంగా ఉంది"
        },
        "mr": {
            "Irrigate now": "आत्ताच पाणी द्या",
            "Wait - Adequate Moisture": "थांबा - जमिनीत पुरेशी ओलावा आहे",
            "Upward trend": "वाढता कल",
            "Downward trend": "घसरता कल",
            "Stable": "स्थिर"
        }
    }

    if target_lang in domain_map and text in domain_map[target_lang]:
        translated = domain_map[target_lang][text]
        _DYNAMIC_CACHE[target_lang][text] = translated
        return translated

    try:
        import concurrent.futures
        from deep_translator import GoogleTranslator
        # Map some dialect codes to GoogleTranslator supported codes
        gt_lang = target_lang
        if target_lang in ['doi', 'mni', 'brx', 'sat', 'mai', 'kok']:
            gt_lang = 'hi'  # Fallback dialect mapping
        elif target_lang == 'or':
            gt_lang = 'or'  # Odia

        def _do_translate():
            return GoogleTranslator(source='auto', target=gt_lang).translate(text)

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(_do_translate)
            translated = future.result(timeout=1.5)

        _DYNAMIC_CACHE[target_lang][text] = translated
        return translated
    except Exception as e:
        # Graceful fallback to original text without hanging
        logger.debug(f"Translation fallback for '{text[:20]}...' to {target_lang}: {e}")
        return text
