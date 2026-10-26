"""Monthly calibration report (M0-04)."""

from nhabe.data.monthly import flag_outliers, monthly_stats, same_month_ratio


def _row(cov20, cov35, max_dbz, rain=0.1):
    return {"cov20": str(cov20), "cov35": str(cov35), "max_dbz": str(max_dbz), "mean_rain": str(rain)}


def test_monthly_stats_counts_rainy_frames_only():
    index = {"202108010000": _row(0.02, 0.002, 45), "202108010010": _row(0.005, 0, 30),
             "202109010000": _row(0.04, 0.008, 50)}
    s = monthly_stats(index)
    assert s["2021-08"]["frames"] == 2 and s["2021-08"]["rainy_frames"] == 1
    assert s["2021-08"]["max_dbz_p50"] == 45 and s["2021-08"]["cov35_over_cov20_median"] == 0.1
    assert s["2021-09"]["cov35_over_cov20_median"] == 0.2


def test_flags_compare_with_the_same_calendar_month():
    def m(r, n=100):
        return {"rainy_frames": n, "cov35_over_cov20_median": r}

    stats = {"2021-11": m(0.03), "2022-11": m(0.13), "2020-11": m(0.11),
             "2022-01": m(0.02), "2021-12": m(0.06), "2022-12": m(0.08), "2023-11": m(0.5, n=10)}
    assert same_month_ratio(stats) == {"2021-11": 0.25, "2022-11": 1.857, "2020-11": 1.375,
                                       "2021-12": 0.75, "2022-12": 1.333}
    assert flag_outliers(stats) == {"2021-11": 0.25}  # 2022-01 has no other January; 2023-11 too few frames
