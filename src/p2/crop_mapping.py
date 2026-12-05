"""P2 Crop-Name Mapping and Validation Module.

Provides robust normalization, aliasing, and validation of crop names
against the official Ministry of Agriculture crop statistics dataset.
"""

import csv
import logging
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger("p2.crop_mapping")

# Official crops known in crop-wise-area-production-yield.csv
OFFICIAL_CROPS = {
    'Apple': 'Fruits',
    'Arcanut (Processed)': 'Plantation Crops',
    'Arecanut': 'Plantation Crops',
    'Arhar/Tur': 'Pulses',
    'Ash Gourd': 'Vegetable',
    'Atcanut (Raw)': 'Plantation Crops',
    'Bajra': 'Cereals',
    'Banana': 'Fruits',
    'Barley': 'Cereals',
    'Beet Root': 'Vegetable',
    'Ber': 'Fruits',
    'Bhindi': 'Vegetable',
    'Bitter Gourd': 'Vegetable',
    'Black Pepper': 'Spices',
    'Bottle Gourd': 'Vegetable',
    'Brinjal': 'Vegetable',
    'Cabbage': 'Vegetable',
    'Cardamom': 'Spices',
    'Carrot': 'Vegetable',
    'Cashewnut': 'Plantation Crops',
    'Cashewnut Processed': 'Plantation Crops',
    'Cashewnut Raw': 'Plantation Crops',
    'Castor Seed': 'Oilseeds',
    'Cauliflower': 'Vegetable',
    'Citrus Fruit': 'Fruits',
    'Coconut': 'Plantation Crops',
    'Coffee': 'Plantation Crops',
    'Colocosia': 'Vegetable',
    'Cond-Spcs Other': 'Spices',
    'Coriander': 'Spices',
    'Cotton(Lint)': 'Fiber Crops',
    'Cowpea(Lobia)': 'Pulses',
    'Cucumber': 'Vegetable',
    'Drum Stick': 'Vegetable',
    'Dry Chillies': 'Spices',
    'Dry Ginger': 'Spices',
    'Garlic': 'Spices',
    'Ginger': 'Spices',
    'Gram': 'Pulses',
    'Grapes': 'Fruits',
    'Groundnut': 'Oilseeds',
    'Guar Seed': 'Oilseeds',
    'Horse-Gram': 'Pulses',
    'Jack Fruit': 'Fruits',
    'Jobster': 'Cereals',
    'Jowar': 'Cereals',
    'Jute': 'Fiber Crops',
    'Jute & Mesta': 'Fiber Crops',
    'Kapas': 'Fiber Crops',
    'Khesari': 'Pulses',
    'Korra': 'Cereals',
    'Lab-Lab': 'Pulses',
    'Lemon': 'Fruits',
    'Linseed': 'Oilseeds',
    'Litchi': 'Fruits',
    'Maize': 'Cereals',
    'Mango': 'Fruits',
    'Masoor': 'Pulses',
    'Mesta': 'Fiber Crops',
    'Moong(Green Gram)': 'Pulses',
    'Moth': 'Pulses',
    'Niger Seed': 'Oilseeds',
    'Onion': 'Vegetable',
    'Orange': 'Fruits',
    'Other Cereals': 'Cereals',
    'Other Citrus Fruit': 'Fruits',
    'Other Dry Fruit': 'Fruits',
    'Other Fresh Fruits': 'Fruits',
    'Other Kharif Pulses': 'Pulses',
    'Other Misc. Pulses': 'Pulses',
    'Other Oilseeds': 'Oilseeds',
    'Other Rabi Pulses': 'Pulses',
    'Other Summer Pulses': 'Pulses',
    'Other Vegetables': 'Vegetable',
    'Papaya': 'Fruits',
    'Peach': 'Fruits',
    'Pear': 'Fruits',
    'Peas & Beans (Pulses)': 'Pulses',
    'Peas (Vegetable)': 'Vegetable',
    'Perilla': 'Oilseeds',
    'Pineapple': 'Fruits',
    'Plums': 'Fruits',
    'Pome Fruit': 'Fruits',
    'Pome Granet': 'Fruits',
    'Potato': 'Vegetable',
    'Ragi': 'Cereals',
    'Rajmash Kholar': 'Pulses',
    'Rapeseed &Mustard': 'Oilseeds',
    'Redish': 'Vegetable',
    'Ribed Guard': 'Vegetable',
    'Rice': 'Cereals',
    'Ricebean (Nagadal)': 'Pulses',
    'Rubber': 'Plantation Crops',
    'Safflower': 'Oilseeds',
    'Samai': 'Cereals',
    'Sannhamp': 'Fiber Crops',
    'Sapota': 'Fruits',
    'Sesamum': 'Oilseeds',
    'Small Millets': 'Cereals',
    'Snak Guard': 'Vegetable',
    'Soyabean': 'Oilseeds',
    'Sugarcane': 'Sugar',
    'Sunflower': 'Oilseeds',
    'Sweet Potato': 'Vegetable',
    'Tapioca': 'Vegetable',
    'Tea': 'Plantation Crops',
    'Tobacco': 'Drugs And Narcotics',
    'Tomato': 'Vegetable',
    'Turmeric': 'Spices',
    'Turnip': 'Vegetable',
    'Urad': 'Pulses',
    'Varagu': 'Cereals',
    'Water Melon': 'Fruits',
    'Wheat': 'Cereals',
    'Yam': 'Vegetable',
}

# Standard Alias Mapping: maps variations, synonyms, local Indian names, and common typos to official names
CROP_ALIASES: Dict[str, List[str]] = {
    "Rice": [
        "paddy", "rice", "kharif paddy", "rabi paddy", "summer paddy", "transplanted paddy",
        "direct seeded paddy", "upland paddy", "lowland paddy", "basmati", "dhan", "bhat"
    ],
    "Jowar": [
        "jowar", "sorghum", "kharif jowar", "rabi jowar", "fodder jowar", "jawar", "jowari",
        "great millet", "cholam", "jola"
    ],
    "Bajra": [
        "bajra", "pearl millet", "pearlmillet", "sajje", "bajara", "cumbu", "bajri"
    ],
    "Ragi": [
        "ragi", "finger millet", "fingermillet", "nachni", "nagli", "mandua", "kezhvaragu"
    ],
    "Maize": [
        "maize", "corn", "kharif maize", "rabi maize", "hybrid maize", "makka", "makai"
    ],
    "Wheat": [
        "wheat", "durum wheat", "gehun", "godhumai"
    ],
    "Barley": [
        "barley", "jau", "java"
    ],
    "Small Millets": [
        "small millets", "minor millets", "little millet", "kodo millet", "kodo",
        "proso millet", "barnyard millet", "sawa", "kutki", "chena", "sanwa"
    ],
    "Korra": [
        "korra", "foxtail millet", "navane", "kangni", "setaria", "tenai", "kakum"
    ],
    "Samai": [
        "samai", "sama", "little millet samai"
    ],
    "Varagu": [
        "varagu", "kodo millet varagu"
    ],
    "Arhar/Tur": [
        "redgram", "red gram", "tur", "tuar", "arhar", "pigeonpea", "pigeon pea", "tur dal",
        "togari", "kandi", "redgram dal", "arhar dal"
    ],
    "Moong(Green Gram)": [
        "greengram", "green gram", "moong", "mung", "mungbean", "mung bean", "summer moong",
        "summer greengram", "moongbean", "mungbeans", "greengra", "pesalu", "hesaru", "mung dal"
    ],
    "Urad": [
        "blackgram", "black gram", "urad", "urd", "black gram urad", "urdbean", "urd bean",
        "urid", "uradbean", "blackgraim", "minumulu", "uddu", "urad dal"
    ],
    "Gram": [
        "bengalgram", "bengal gram", "chickpea", "chick pea", "gram", "chana", "kabuli chana",
        "desi chana", "senagalu", "kadale", "harbara"
    ],
    "Horse-Gram": [
        "horsegram", "horse gram", "kulthi", "hurali", "ulavalu", "kollu"
    ],
    "Cowpea(Lobia)": [
        "cowpea", "cow pea", "lobia", "chawli", "alasande", "alasandalu", "karamani", "cowpe"
    ],
    "Masoor": [
        "lentil", "masoor", "masur", "masoor dal"
    ],
    "Moth": [
        "moth", "mothbean", "moth bean", "matki"
    ],
    "Khesari": [
        "khesari", "lathyrus", "grass pea", "teora"
    ],
    "Lab-Lab": [
        "lablab", "lab-lab", "field bean", "fieldbean", "avare", "hyacinth bean", "anapakaya"
    ],
    "Peas & Beans (Pulses)": [
        "pulses peas", "rajmash", "rajma", "french bean", "dry beans", "field beanl"
    ],
    "Groundnut": [
        "groundnut", "ground nut", "peanut", "kharif groundnut", "rabi groundnut",
        "summer groundnut", "moongphali", "verusenaga", "kadlekai", "shengdana"
    ],
    "Soyabean": [
        "soybean", "soyabean", "soya bean", "soy bean", "soya", "bhatmash"
    ],
    "Sunflower": [
        "sunflower", "sun flower", "surajmukhi", "suryakanti"
    ],
    "Safflower": [
        "safflower", "kardai", "kusum", "kusuma"
    ],
    "Sesamum": [
        "sesamum", "sesame", "til", "gingelly", "seasamum", "nuvvulu", "ellu"
    ],
    "Niger Seed": [
        "niger", "nigerseed", "niger seed", "ramtil", "khurasani", "valesulu"
    ],
    "Castor Seed": [
        "castor", "castor seed", "arandi", "amudamu", "haralu"
    ],
    "Linseed": [
        "linseed", "flax", "alsi", "avise"
    ],
    "Rapeseed &Mustard": [
        "mustard", "rapeseed", "rapeseed mustard", "rape seed and mustard",
        "rapeseed and mustard", "taramira", "toria", "sarson", "rai", "kadugu"
    ],
    "Cotton(Lint)": [
        "cotton", "bt cotton", "desi cotton", "hybrid cotton", "american cotton",
        "rainfed cotton", "irrigated cotton", "kapas", "patti", "kapasi"
    ],
    "Sugarcane": [
        "sugarcane", "sugar cane", "ganna", "kabbu", "cheruku"
    ],
    "Guar Seed": [
        "guar", "clusterbean", "cluster bean", "guar seed", "custerbean", "custer bean", "gavar"
    ],
    "Mesta": [
        "mesta", "kenaf", "gogu"
    ],
    "Sannhamp": [
        "sunhemp", "sunnhemp", "sannhamp", "sun hemp", "sanai", "janumu"
    ],
    "Tobacco": [
        "tobacco", "tambaku", "pogaku"
    ],
    "Dry Chillies": [
        "chilli", "chillies", "chilly", "chillis", "dry chilli", "dry chillies",
        "red chilli", "chili", "mirchi"
    ],
    "Turmeric": [
        "turmeric", "haldi", "pasupu", "arishina"
    ],
    "Ginger": [
        "ginger", "adrak", "allam", "shunti"
    ],
    "Dry Ginger": [
        "dry ginger", "sonth"
    ],
    "Coriander": [
        "coriander", "dhania", "dhaniya", "kothimira"
    ],
    "Garlic": [
        "garlic", "lahsun", "vellulli", "bellulli"
    ],
    "Onion": [
        "onion", "kharif onion", "rabi onion", "pyaz", "ulli", "eerulli", "kanda"
    ],
    "Potato": [
        "potato", "alu", "aloo", "batata", "bangaladumpa"
    ],
    "Sweet Potato": [
        "sweet potato", "sweetpotato", "shakarkand", "chilagada dumpa"
    ],
    "Tapioca": [
        "tapioca", "cassava", "maravalli", "karrapendalam"
    ],
    "Tomato": [
        "tomato", "tamatar", "thakkali"
    ],
    "Brinjal": [
        "brinjal", "eggplant", "baingan", "vankaya", "badane"
    ],
    "Bhindi": [
        "bhindi", "okra", "lady finger", "ladys finger", "bhendi", "bendakaya"
    ],
    "Cabbage": [
        "cabbage", "patta gobhi"
    ],
    "Cauliflower": [
        "cauliflower", "phool gobhi"
    ],
    "Carrot": [
        "carrot", "gajar"
    ],
    "Redish": [
        "radish", "redish", "mooli", "mullangi"
    ],
    "Cucumber": [
        "cucumber", "kheera", "kakdi"
    ],
    "Bottle Gourd": [
        "bottle gourd", "bottlegourd", "lauki", "sorakaya"
    ],
    "Bitter Gourd": [
        "bitter gourd", "bittergourd", "karela", "kakarkaya"
    ],
    "Ash Gourd": [
        "ash gourd", "ashgourd", "petha", "boodida gummadikaya"
    ],
    "Ribed Guard": [
        "ridge gourd", "ribbed gourd", "ribed guard", "turai", "beerakaya"
    ],
    "Snak Guard": [
        "snake gourd", "snak guard", "chichinda", "potlakaya"
    ],
    "Drum Stick": [
        "drumstick", "drum stick", "moringa", "sahjan", "munagakaya"
    ],
    "Peas (Vegetable)": [
        "green peas", "vegetable peas", "matar"
    ],
    "Other Vegetables": [
        "vegetables", "vegetable", "vegitables", "leafy vegetables",
        "coccinia", "dondakaya", "kundru", "cluster bean vegetable", "beans"
    ],
    "Other Fresh Fruits": [
        "guava", "ber", "aonla", "amla", "custard apple", "sitaphal", "fig", "anjeer"
    ],
    "Banana": [
        "banana", "kela", "arati"
    ],
    "Mango": [
        "mango", "aam", "mamidi"
    ],
    "Grapes": [
        "grapes", "grape", "angur", "draksha"
    ],
    "Papaya": [
        "papaya", "papita", "boppayi"
    ],
    "Sapota": [
        "sapota", "chiku", "chikoo"
    ],
    "Pome Granet": [
        "pomegranate", "pomegranet", "pome granate", "anar", "danimma"
    ],
    "Citrus Fruit": [
        "citrus", "sweet orange", "mosambi", "mosambi sweet orange", "battai"
    ],
    "Orange": [
        "orange", "nagpur orange", "mandarin", "santra"
    ],
    "Lemon": [
        "lemon", "lime", "acid lime", "nimbu", "elamichai"
    ],
    "Water Melon": [
        "watermelon", "water melon", "tarbuj", "puchakaya"
    ],
    "Jack Fruit": [
        "jackfruit", "jack fruit", "kathal", "panasa"
    ],
    "Coconut": [
        "coconut", "nariyal", "kobbari", "tengu"
    ],
    "Arecanut": [
        "arecanut", "areca nut", "areca", "supari", "adike", "vakka"
    ],
    "Cashewnut": [
        "cashew", "cashewnut", "cashew nut", "kaju", "jeedipappu"
    ],
    "Black Pepper": [
        "pepper", "black pepper", "kali mirch", "miriyalu"
    ],
    "Cardamom": [
        "cardamom", "elaichi", "elakulu"
    ],
}

# Non-crop entities that appear in contingency planning text
NON_CROP_KEYWORDS = {
    "fallow", "no change", "nochange", "gap filling", "thinning", "mulching",
    "intercropping", "intercrop", "pasture", "grass", "fodder", "silvi", "silvipasture",
    "green manure", "green manuring", "lucerne", "napier", "hybrid napier", "stylo",
    "subabul", "azolla", "weed", "weeding", "tillage", "ploughing", "dibbling"
}

# Regex to strip qualifier words
QUALIFIERS = re.compile(
    r"\b(kharif|rabi|summer|late|early|irrigated|rainfed|sole|hybrid|local|desi|improved|"
    r"transplanted|direct seeded|variety|varieties|seeds?|crops?|dal|cultivation|sowing)\b",
    re.I
)


def normalize_crop_name(name: str) -> str:
    """Normalize crop name: lowercase, strip accents, punctuation, and extra whitespace."""
    if not name:
        return ""
    # Unicode normalize
    text = unicodedata.normalize("NFKD", name).lower()
    # Remove contents inside parentheses e.g. "Paddy (Kharif)" -> "Paddy "
    text = re.sub(r"\(.*?\)", "", text)
    text = re.sub(r"\[.*?\]", "", text)
    # Replace slashes, dashes, commas with space
    text = re.sub(r"[/\\,\-_:;+]", " ", text)
    # Remove non-alpha except space
    text = re.sub(r"[^a-z\s]", "", text)
    # Collapse whitespace
    return " ".join(text.split())


def clean_lookup_key(text: str) -> str:
    """Key for exact hash lookup: only alphanumeric characters."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


# Build lookup index
_LOOKUP_INDEX: Dict[str, str] = {}
# 1. Add official crop names
for crop in OFFICIAL_CROPS:
    _LOOKUP_INDEX[clean_lookup_key(crop)] = crop
# 2. Add aliases
for crop, aliases in CROP_ALIASES.items():
    for alias in aliases:
        _LOOKUP_INDEX[clean_lookup_key(alias)] = crop


def map_crop_name(raw_name: str) -> Tuple[Optional[str], str, float]:
    """Map raw input string to an official crop name.
    
    Returns:
        (standard_name, match_type, confidence)
        match_type is one of: 'exact', 'alias', 'non_crop', 'unknown'
        confidence is between 0.0 and 1.0
    """
    if not raw_name or not raw_name.strip():
        return None, "empty", 0.0

    raw_clean = raw_name.strip()
    norm = normalize_crop_name(raw_clean)
    k = clean_lookup_key(raw_clean)

    # 1. Check if non-crop / management practice
    if any(nc in norm for nc in NON_CROP_KEYWORDS) or k in {"fallow", "nochange"}:
        return None, "non_crop", 1.0

    # 2. Exact match against official crops
    if k in _LOOKUP_INDEX:
        target = _LOOKUP_INDEX[k]
        match_type = "exact" if clean_lookup_key(target) == k else "alias"
        return target, match_type, 1.0

    # 3. Match normalized name (without parentheses/punctuation)
    norm_k = clean_lookup_key(norm)
    if norm_k in _LOOKUP_INDEX:
        target = _LOOKUP_INDEX[norm_k]
        return target, "alias", 0.95

    # 4. Strip qualifiers (kharif, rabi, desi, hybrid, etc.)
    stripped = QUALIFIERS.sub("", norm)
    stripped_k = clean_lookup_key(stripped)
    if stripped_k in _LOOKUP_INDEX:
        target = _LOOKUP_INDEX[stripped_k]
        return target, "alias", 0.90

    # 5. Check first token before conjunctions (e.g. "Paddy or Maize", "Cotton + Pigeonpea")
    tokens = re.split(r"\s+(?:or|and|\+)\s+", norm)
    if len(tokens) > 1:
        first_k = clean_lookup_key(tokens[0])
        if first_k in _LOOKUP_INDEX:
            return _LOOKUP_INDEX[first_k], "partial_first_crop", 0.80

    # Unmatched
    return None, "unknown", 0.0


def validate_crop_dataset(names: List[str]) -> Dict[str, any]:
    """Validate a list of crop names and produce an audit report."""
    results = []
    matched_count = 0
    non_crop_count = 0
    unmatched = []

    for name in names:
        std_name, m_type, conf = map_crop_name(name)
        crop_type = OFFICIAL_CROPS.get(std_name, "") if std_name else ""
        if m_type in ("exact", "alias", "partial_first_crop"):
            matched_count += 1
        elif m_type == "non_crop":
            non_crop_count += 1
        else:
            unmatched.append(name)

        results.append({
            "input_name": name,
            "mapped_name": std_name or "",
            "crop_type": crop_type,
            "match_type": m_type,
            "confidence": conf,
            "needs_review": m_type == "unknown" or conf < 0.85
        })

    total = len(names)
    coverage = (matched_count / total * 100.0) if total > 0 else 0.0

    return {
        "total_names": total,
        "matched_crops": matched_count,
        "non_crops_identified": non_crop_count,
        "unmatched_count": len(unmatched),
        "coverage_percent": round(coverage, 2),
        "unmatched_samples": unmatched[:20],
        "records": results
    }


def export_validation_csv(records: List[Dict[str, any]], out_path: Path):
    """Write validation results to CSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["input_name", "mapped_name", "crop_type", "match_type", "confidence", "needs_review"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    logger.info(f"Validation report saved to {out_path}")


if __name__ == "__main__":
    test_crops = [
        "Paddy", "kharif paddy", "Sorghum", "Redgram", "Bengal gram",
        "Hybrid Maize", "Bt Cotton", "Ground nut", "Fallow", "No change",
        "Soybean (JS-335)", "Clusterbean", "Finger millet (Ragi)",
        "Unknown Exotic Weed"
    ]
    audit = validate_crop_dataset(test_crops)
    print("--- Crop Mapping Audit ---")
    print(f"Total: {audit['total_names']}, Matched: {audit['matched_crops']}, "
          f"Non-crop: {audit['non_crops_identified']}, Unmatched: {audit['unmatched_count']}")
    print(f"Coverage: {audit['coverage_percent']}%")
    for r in audit['records']:
        print(f"  {r['input_name']:<25} -> {r['mapped_name']:<20} ({r['match_type']}, conf={r['confidence']})")
