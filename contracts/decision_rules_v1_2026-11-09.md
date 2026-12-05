# Decision rules

Used by the Judge and Verifier agents (Person 4) and the rule-based checker (Person 5). Change only if all five agree.

Labels: supported, contradicted, not_enough_evidence. Missing data always gives not_enough_evidence.

| Claim type | supported | contradicted | otherwise |
| --- | --- | --- | --- |
| rainfall_normal | Recent vs old change under 10%, or not significant | Change of 10% or more AND significant (corrected p < 0.05) | not_enough_evidence |
| onset_normal | Median onset shift under 7 days, or not significant | Shift of 7+ days AND significant (corrected p < 0.05) | not_enough_evidence |
| normal_crop | Ranked in top 5 in the recent window AND area fell by less than 50% | Ranked below 10th, OR area fell by 50% or more | not_enough_evidence |
| sowing_window | Recent median onset falls inside the window | Recent median onset more than 7 days outside the window | not_enough_evidence |
| recommended_action | Crop grown in the recent window AND its area share rises in deficient years | Crop never recorded in the district from 2011-12 to 2022-23 | not_enough_evidence |

Periods:
- Rainfall: old 1981-2010, recent 2011-2025.
- Crop windows: old 2010-11 to 2012-13, recent 2020-21 to 2022-23 (a crop year is labelled by its start year).

Definitions:
- Dry day: less than 2.5 mm. Heavy-rain day: 64.5 mm or more.
- Deficient year: June-September rain at or below 80% of the district's 1981-2010 mean.
- Monsoon onset: first day from 1 June with 20 mm or more over 3 days, not followed by a dry spell of 7+ days within 30 days.
