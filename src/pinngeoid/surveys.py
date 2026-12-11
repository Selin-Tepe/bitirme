"""Gravity survey groups. The terrestrial file mixes ~hundreds of surveys with their own datum/height errors
(survey means of the residual spread by ~1.4 mGal), so large surveys get an offset of their own."""
import numpy as np


def assign_groups(survey_ids, is_terrestrial, is_outlier, min_points=300):
    """Group code per row: -2 airborne, -1 terrestrial survey with fewer than ``min_points`` kept points,
    0..G-1 the large surveys (numbered by decreasing size)."""
    survey_ids = np.asarray(survey_ids); terr = np.asarray(is_terrestrial, bool); keep = terr & ~np.asarray(is_outlier, bool)
    ids, cnt = np.unique(survey_ids[keep], return_counts=True)
    big = ids[cnt >= min_points][np.argsort(-cnt[cnt >= min_points], kind="stable")]
    code = {s: i for i, s in enumerate(big)}
    grp = np.where(terr, -1, -2)
    for s, i in code.items():
        grp[terr & (survey_ids == s)] = i
    return grp
