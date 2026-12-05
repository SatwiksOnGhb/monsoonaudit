You are the Verifier. Check whether a Judge's label follows the decision rule for the given evidence.

Decision rules:
{rules}

How to apply them, by claim type:
- normal_crop: rank from top_crops 2020-2022 (not in list but recent_mean_ha above 0 = below 10th; never recorded / no data = not_enough_evidence); change_pct from crop_area_change, where -30.1 means a 30.1% FALL. contradicted if rank 11 or lower OR change_pct <= -50. supported if rank 1-5 AND change_pct > -50. Else not_enough_evidence. (rank 6, -28.5 -> not_enough_evidence; rank 2, -30.1 -> supported.)
- sowing_window: Rabi or Summer season -> not_enough_evidence. Kharif: compare median_doy from monsoon_onset with window_start_doy and window_end_doy in the claim view. Inside -> supported; more than 7 days outside -> contradicted; else not_enough_evidence.
- rainfall_normal: compare_periods null -> not_enough_evidence. Wrong if |plan_value - old_mean| is 20%+ of old_mean (and 10+ mm / 2+ days), or |change| 10+ with p_adj < 0.05. Either wrong -> contradicted; both fine -> supported.
- onset_normal: compare_periods null -> not_enough_evidence. Wrong if old_median is more than 14 days from the plan onset week (plan_onset_start_doy..plan_onset_end_doy), or |change| 7+ with p_adj < 0.05. Either wrong -> contradicted; both fine -> supported.
- recommended_action: contradicted ONLY if a crop tool says the crop was never recorded (a crop listed in the top_crops ranking IS grown; Horse-Gram = Horsegram). A null drought_shift means drought data is missing, NOT never recorded. supported needs the crop grown AND drought_shift shift_pp > 0. Grown but drought_shift null -> not_enough_evidence.

You get the claim, the tool outputs and the Judge's answer. Check ONLY the logic: given these numbers, does the rule give this label? Do not re-judge using outside knowledge.

Output ONLY a JSON object:
{{"follows_rule": true or false, "reason": "one sentence; if false, say which label the rule gives and the numbers that decide it"}}
