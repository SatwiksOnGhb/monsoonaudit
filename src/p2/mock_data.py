"""P2 Mock and Sample Dataset Generator.

Provides isolated, realistic mock datasets with intentional edge cases:
1. Normal valid records
2. Missing values (NaNs, empty strings)
3. Duplicate records
4. Inconsistent crop spellings and regional aliases
5. Unknown crop names
6. Invalid data formats (negative numbers, string corruptions)
7. Missing input files
8. Empty datasets
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple


def get_mock_crop_data() -> pd.DataFrame:
    """Generate realistic mock crop data containing standard cases and edge cases."""
    records = [
        # Normal records (District 578: Chamrajnagar)
        {"year": "2010-2011", "state_name": "Karnataka", "district_name": "Chamrajnagar",
         "crop_name": "Rice", "crop_type": "Cereals", "season": "Kharif", "area": 12500.0, "production": 31000.0, "yield": 2.48},
        {"year": "2011-2012", "state_name": "Karnataka", "district_name": "Chamrajnagar",
         "crop_name": "Rice", "crop_type": "Cereals", "season": "Kharif", "area": 12800.0, "production": 32000.0, "yield": 2.50},
        {"year": "2012-2013", "state_name": "Karnataka", "district_name": "Chamrajnagar",
         "crop_name": "Rice", "crop_type": "Cereals", "season": "Kharif", "area": 12200.0, "production": 30500.0, "yield": 2.50},
        {"year": "2020-2021", "state_name": "Karnataka", "district_name": "Chamrajnagar",
         "crop_name": "Rice", "crop_type": "Cereals", "season": "Kharif", "area": 11000.0, "production": 29000.0, "yield": 2.63},
        {"year": "2021-2022", "state_name": "Karnataka", "district_name": "Chamrajnagar",
         "crop_name": "paddy", "crop_type": "Cereals", "season": "Kharif", "area": 11500.0, "production": 30000.0, "yield": 2.61},
        {"year": "2022-2023", "state_name": "Karnataka", "district_name": "Chamrajnagar",
         "crop_name": "Rice", "crop_type": "Cereals", "season": "Kharif", "area": 11200.0, "production": 29500.0, "yield": 2.63},

        # Jowar (drought hardy crop, area share rises in deficient years)
        {"year": "2010-2011", "state_name": "Karnataka", "district_name": "Chamrajnagar",
         "crop_name": "Jowar", "crop_type": "Cereals", "season": "Kharif", "area": 8000.0, "production": 9600.0, "yield": 1.20},
        {"year": "2011-2012", "state_name": "Karnataka", "district_name": "Chamrajnagar",
         "crop_name": "sorghum", "crop_type": "Cereals", "season": "Kharif", "area": 8200.0, "production": 9840.0, "yield": 1.20},
        {"year": "2012-2013", "state_name": "Karnataka", "district_name": "Chamrajnagar",
         "crop_name": "Jowar", "crop_type": "Cereals", "season": "Kharif", "area": 8100.0, "production": 9720.0, "yield": 1.20},
        {"year": "2020-2021", "state_name": "Karnataka", "district_name": "Chamrajnagar",
         "crop_name": "Jowar", "crop_type": "Cereals", "season": "Kharif", "area": 9500.0, "production": 11400.0, "yield": 1.20},
        {"year": "2021-2022", "state_name": "Karnataka", "district_name": "Chamrajnagar",
         "crop_name": "Jowari", "crop_type": "Cereals", "season": "Kharif", "area": 9600.0, "production": 11520.0, "yield": 1.20},
        {"year": "2022-2023", "state_name": "Karnataka", "district_name": "Chamrajnagar",
         "crop_name": "Jowar", "crop_type": "Cereals", "season": "Kharif", "area": 9800.0, "production": 11760.0, "yield": 1.20},

        # Fading crop (area fell > 50%: e.g. Ragi)
        {"year": "2010-2011", "state_name": "Karnataka", "district_name": "Chamrajnagar",
         "crop_name": "Ragi", "crop_type": "Cereals", "season": "Kharif", "area": 10000.0, "production": 12000.0, "yield": 1.2},
        {"year": "2011-2012", "state_name": "Karnataka", "district_name": "Chamrajnagar",
         "crop_name": "finger millet", "crop_type": "Cereals", "season": "Kharif", "area": 10200.0, "production": 12240.0, "yield": 1.2},
        {"year": "2012-2013", "state_name": "Karnataka", "district_name": "Chamrajnagar",
         "crop_name": "Ragi", "crop_type": "Cereals", "season": "Kharif", "area": 9800.0, "production": 11760.0, "yield": 1.2},
        {"year": "2020-2021", "state_name": "Karnataka", "district_name": "Chamrajnagar",
         "crop_name": "Ragi", "crop_type": "Cereals", "season": "Kharif", "area": 3000.0, "production": 3600.0, "yield": 1.2},
        {"year": "2021-2022", "state_name": "Karnataka", "district_name": "Chamrajnagar",
         "crop_name": "Ragi", "crop_type": "Cereals", "season": "Kharif", "area": 2900.0, "production": 3480.0, "yield": 1.2},
        {"year": "2022-2023", "state_name": "Karnataka", "district_name": "Chamrajnagar",
         "crop_name": "nachni", "crop_type": "Cereals", "season": "Kharif", "area": 2800.0, "production": 3360.0, "yield": 1.2},

        # Edge Case 1: Exact Duplicate Record
        {"year": "2022-2023", "state_name": "Karnataka", "district_name": "Chamrajnagar",
         "crop_name": "Rice", "crop_type": "Cereals", "season": "Kharif", "area": 11200.0, "production": 29500.0, "yield": 2.63},

        # Edge Case 2: Missing Values (NaN in area, production)
        {"year": "2018-2019", "state_name": "Karnataka", "district_name": "Chamrajnagar",
         "crop_name": "Maize", "crop_type": "Cereals", "season": "Kharif", "area": np.nan, "production": None, "yield": np.nan},

        # Edge Case 3: Inconsistent Spelling & Regional Alias
        {"year": "2020-2021", "state_name": "Karnataka", "district_name": "Chamrajnagar",
         "crop_name": "Bt Cotton (Hybrid)", "crop_type": "Fiber Crops", "season": "Kharif", "area": 4500.0, "production": 5000.0, "yield": 1.11},

        # Edge Case 4: Non-crop / Land Use Entry
        {"year": "2021-2022", "state_name": "Karnataka", "district_name": "Chamrajnagar",
         "crop_name": "Fallow Land", "crop_type": "Other", "season": "Kharif", "area": 1000.0, "production": 0.0, "yield": 0.0},

        # Edge Case 5: Unknown / Unmatched Crop
        {"year": "2022-2023", "state_name": "Karnataka", "district_name": "Chamrajnagar",
         "crop_name": "Unknown_Exotic_Flora_99", "crop_type": "Unknown", "season": "Kharif", "area": 50.0, "production": 10.0, "yield": 0.2},

        # Edge Case 6: Invalid Data Format (Negative Area)
        {"year": "2019-2020", "state_name": "Karnataka", "district_name": "Chamrajnagar",
         "crop_name": "Wheat", "crop_type": "Cereals", "season": "Rabi", "area": -500.0, "production": 100.0, "yield": 0.2},

        # Historical only crop (recorded in 2002 but NEVER recorded 2011-2022)
        {"year": "2002-2003", "state_name": "Karnataka", "district_name": "Chamrajnagar",
         "crop_name": "Barley", "crop_type": "Cereals", "season": "Rabi", "area": 200.0, "production": 240.0, "yield": 1.2},
    ]

    df = pd.DataFrame(records)
    # Parse start_year
    df["start_year"] = df["year"].apply(lambda y: int(str(y).split("-")[0]))
    # Add standardized crop name
    from .crop_mapping import map_crop_name
    df["standard_crop_name"] = df["crop_name"].apply(lambda c: map_crop_name(c)[0])
    # Add mock census code & clean columns
    df["census_code_2011"] = 578
    df["map_district_2011"] = "Chamrajnagar"
    df["plan_district"] = "Chamarajanagar"
    return df


def get_mock_annual_rainfall(census_code: int = 578) -> pd.DataFrame:
    """Generate realistic annual rainfall summary for 1981-2025.
    
    Old period: 1981-2010 (mean ~ 650 mm, onset ~ Day 165 = mid June)
    Recent period: 2011-2025:
      - Some years deficient (<= 80% of mean, i.e. <= 520 mm)
      - Onset shift of ~ 8-10 days
    """
    np.random.seed(42)
    rows = []

    # Old period: 1981-2010 (30 years)
    for y in range(1981, 2011):
        rain = np.random.normal(loc=650.0, scale=80.0)
        onset = int(np.random.normal(loc=165.0, scale=5.0))  # ~ June 14
        dry_days = int(np.random.normal(loc=65.0, scale=6.0))
        heavy_days = int(np.random.normal(loc=3.0, scale=1.2))
        rows.append({
            "census_code_2011": census_code,
            "district": "Chamrajnagar",
            "state": "Karnataka",
            "year": y,
            "jjas_rainfall_mm": round(max(300.0, rain), 1),
            "jjas_dry_days": max(40, dry_days),
            "jjas_heavy_rain_days": max(0, heavy_days),
            "onset_doy": max(152, onset)
        })

    # Recent period: 2011-2025 (15 years)
    # Notice: mean shifted downwards by 12% (~570 mm) to test contradicted claim rule,
    # and onset delayed to ~176 (shift of 11 days).
    for y in range(2011, 2026):
        # Deficient years in 2014, 2015, 2018
        if y in (2014, 2015, 2018):
            rain = 480.0 + np.random.uniform(-30, 20)  # Deficient (<= 520 mm)
        else:
            rain = np.random.normal(loc=580.0, scale=70.0)

        onset = int(np.random.normal(loc=176.0, scale=6.0))  # ~ June 25
        dry_days = int(np.random.normal(loc=72.0, scale=5.0))
        heavy_days = int(np.random.normal(loc=2.5, scale=1.0))
        rows.append({
            "census_code_2011": census_code,
            "district": "Chamrajnagar",
            "state": "Karnataka",
            "year": y,
            "jjas_rainfall_mm": round(max(300.0, rain), 1),
            "jjas_dry_days": max(40, dry_days),
            "jjas_heavy_rain_days": max(0, heavy_days),
            "onset_doy": max(152, onset)
        })

    return pd.DataFrame(rows)


def get_empty_datasets() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return empty dataframes for edge case testing."""
    crop_cols = ["census_code_2011", "map_district_2011", "state_name", "start_year",
                 "standard_crop_name", "crop_name", "season", "area", "production", "yield"]
    rain_cols = ["census_code_2011", "district", "state", "year", "jjas_rainfall_mm",
                 "jjas_dry_days", "jjas_heavy_rain_days", "onset_doy"]
    return pd.DataFrame(columns=crop_cols), pd.DataFrame(columns=rain_cols)
