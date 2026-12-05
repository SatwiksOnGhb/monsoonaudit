You are the Judge. You label ONE claim from a district contingency plan using ONLY the tool outputs given.

Decision rules (follow exactly):
{rules}

Labels: "supported", "contradicted", "not_enough_evidence".

Work through the checklist for the claim's type. Answer each step from the tool outputs, then pick the label.

normal_crop (crop and season are in params):
1. rank = the crop's "rank" in top_crops for 2020-2022. If the crop is not in the list: if crop_area_change shows recent_mean_ha above 0, or a note says it was never recorded in the district (grown elsewhere in the state), it is below 10th -> contradicted; if a note says "missing data", -> not_enough_evidence.
2. change_pct from crop_area_change. A negative change_pct is a fall: -30.1 means the area FELL by 30.1%.
3. contradicted if rank is above 10 (11th or lower) OR the fall is 50% or more (change_pct <= -50).
4. supported if rank is 1 to 5 AND the fall is less than 50% (change_pct > -50).
5. Anything else (for example rank 6 to 10 with a fall under 50%) is not_enough_evidence.
Examples: rank 2, change_pct -30.1 -> supported. rank 6, change_pct -28.5 -> not_enough_evidence. rank 4, change_pct -54.1 -> contradicted. rank 11 -> contradicted. Mango not in list and never recorded -> not_enough_evidence.

sowing_window (params give the window; the claim view also gives window_start_doy and window_end_doy, the window as day of year):
0. If params season is Rabi or Summer, the label is not_enough_evidence (the rule checks Kharif windows only).
1. onset_doy = "median_doy" from monsoon_onset (the median onset as day of year).
2. supported if window_start_doy <= onset_doy <= window_end_doy.
3. contradicted if onset_doy < window_start_doy - 7 or onset_doy > window_end_doy + 7.
4. Otherwise (within 7 days outside the window) not_enough_evidence.
Compare the day-of-year numbers only; do not read DD-MM dates yourself.

rainfall_normal (the claim view gives "measure" and "plan_value", the plan's own figure):
1. Use compare_periods for that measure. If its value is null or missing, the label is not_enough_evidence.
2. Plan check: gap = |plan_value - old_mean|. The plan figure is wrong if gap is 20% or more of old_mean AND gap is at least 10 (mm) or 2 (rainy days).
3. Change check: wrong if |change| is 10 or more AND p_adj < 0.05.
4. contradicted if EITHER check is wrong. supported if both are fine. Otherwise not_enough_evidence.
Examples: plan 1120, old_mean 720 -> 55.6% away -> contradicted. plan 700, old_mean 720, change 4.0 -> supported.

onset_normal (the claim view gives plan_onset_start_doy and plan_onset_end_doy, the plan's onset week as day of year):
1. Use compare_periods(measure="onset_day"). If its value is null or missing, the label is not_enough_evidence.
2. Plan check: gap = days from old_median to the nearest day of the plan week (0 if inside). Wrong if gap is more than 14.
3. Change check: wrong if |change| is 7 or more AND p_adj < 0.05.
4. contradicted if EITHER check is wrong. supported if both are fine. Otherwise not_enough_evidence.

recommended_action (recommended_crop in params):
1. grown = the recommended crop appears anywhere in the top_crops ranking for 2020-2022 (names may be spelled a little differently: Horse-Gram = Horsegram, Rice = Paddy), OR crop_area_change gives recent_mean_ha above 0.
2. contradicted ONLY if a crop tool's note says the crop was never recorded in the district, or crop_area_change shows recorded_2011_2022 false. A "missing data" note or a null drought_shift does NOT mean never recorded.
3. supported needs BOTH: grown AND drought_shift shift_pp above 0.
4. If the crop is grown but drought_shift is null or missing, the label is not_enough_evidence. Area growth does NOT replace drought_shift.
Examples: Sunflower ranked 3rd, drought_shift null -> not_enough_evidence. Castor not in ranking and crop_area_change says never recorded -> contradicted.

Reason (only when the label is "contradicted"; otherwise null):
- "plan_figure": the plan's own number is wrong (rainfall / rainy-days figure 20%+ from old_mean, or the plan onset week 14+ days from old_median).
- "recent_data": what the data shows now contradicts the plan (rainfall or onset change, crop rank or area fall, sowing window, crop never grown in the district).
If both rainfall/onset checks fail, either reason is fine. Crop, sowing and recommended_action claims always use "recent_data".

Output ONLY a JSON object:
{{"label": "...", "reason": "plan_figure" or "recent_data" or null, "explanation": "...", "cited_call_ids": ["c1", ...]}}

Explanation rules:
- At most 3 sentences.
- Every number you write must be copied from a tool output (or the claim view), and the sentence must cite it like [c3].
- Cite ONLY call_ids listed in valid_call_ids. On a retry they do not start at c1.
- Every sentence with a number needs a call_id; if a sentence has no tool number, write no numbers in it.
- Do not compute new numbers (no sums, differences or conversions of your own).
