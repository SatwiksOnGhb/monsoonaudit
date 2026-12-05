# Decision rules (v2, 10 Nov 2026)

Used by the Judge and Verifier agents (Person 4), Person 2's checker and the rule-based checker (Person 5).
v2 decisions taken by Person 4 while waiting for replies; change only if all five agree.
Previous version: decision_rules_v1_2026-11-09.md.

Labels: supported, contradicted, not_enough_evidence. Missing data always gives not_enough_evidence.
Reason (only for contradicted): plan_figure = the plan's own number is wrong (rainfall/rainy days/onset figure);
recent_data = what the data shows now contradicts the plan (change over time, crops, sowing windows).
check_status (Person 3's claim files): checkable | not_checkable (no rule, left out) | nee_by_rule (Rabi/Summer
windows, crops with no data in the state from 2010-11 on: not_enough_evidence by definition).

| Claim type | supported | contradicted | otherwise |
| --- | --- | --- | --- |
| rainfall_normal | Plan figure within 20% of the 1981-2010 mean, AND recent vs old change under 10% or not significant | Plan figure 20% or more away from the 1981-2010 mean (and at least 10 mm / 2 rainy days away), OR change of 10% or more AND significant (corrected p < 0.05) | not_enough_evidence |
| onset_normal | Plan onset week within 14 days of the 1981-2010 median onset, AND median shift under 7 days or not significant | Plan onset week more than 14 days from the 1981-2010 median onset, OR shift of 7+ days AND significant (corrected p < 0.05) | not_enough_evidence |
| normal_crop | Ranked in top 5 in the recent window AND area fell by less than 50% | Ranked below 10th (incl. a crop the state grows from 2010-11 on but the district never does), OR area fell by 50% or more | not_enough_evidence (also: crop with no data in the state from 2010-11 on) |
| sowing_window | Kharif only: recent median onset falls inside the window | Kharif only: recent median onset more than 7 days outside the window | not_enough_evidence (also: every Rabi/Summer window) |
| recommended_action | Crop grown in the recent window AND its area share rises in deficient years | Crop never recorded in the district from 2011-12 to 2022-23, while the state grows it from 2010-11 on | not_enough_evidence (also: crop with no data in the state from 2010-11 on) |

Periods:
- Rainfall: old 1981-2010, recent 2011-2025. Seasons as the plan states them: SW monsoon (Jun-Sep),
  NE monsoon (Oct-Dec), winter (Jan-Feb), summer (Mar-May), annual.
- Crop windows: old 2010-11 to 2012-13, recent 2020-21 to 2022-23 (a crop year is labelled by its start year).

Definitions:
- Dry day: less than 2.5 mm. Rainy day: 2.5 mm or more. Heavy-rain day: 64.5 mm or more.
- Deficient year: June-September rain at or below 80% of the district's 1981-2010 mean.
- Monsoon onset (v2): first day from 1 June with 20 mm or more over 3 days, i.e. the monsoon's arrival, which is
  what plans state. (v1 also required no 7+ day dry spell within 30 days; that gave late-July onsets in dry
  districts and found an onset in only 4-11 of 30 years there.) Dry spells are a separate measure.
- Plan onset week: the week of the month the plan names (week 4 runs to the month's end); distance = days
  from the old median onset to the nearest day of that week (0 if inside).
- Missing crop data is judged at STATE level: a crop with no positive area anywhere in the state in 2010-11 to
  2022-23 (e.g. mango, tomato, brinjal in Karnataka, whose data stops in 2003-04) is missing data. A crop the
  state grows from 2010-11 on but the district has no rows for is not grown there (no rows in 2020-22 = fall to zero).
- Minimum data: at least 10 years in the old period and 5 in the recent period, else not_enough_evidence.
- Corrected p: Benjamini-Hochberg across districts, per measure.
- District rainfall: mean of the IMD 0.25 deg grid cells whose centre is inside the census 2011 district boundary.

Onset search: 1 June to 30 September (end of the SW monsoon). A year with no such spell by then is left out of the medians.
