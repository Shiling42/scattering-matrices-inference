"""Write report/numbers.tex from the outputs of the check scripts (run the checks first)."""
import json
import math
import os

from common import HERE

J = lambda name: json.load(open(os.path.join(HERE, name)))
lp, path, ring, force = (J("check_lp_dominates_output.json"), J("check_path_exact_output.json"),
                         J("check_ring_branches_output.json"), J("check_force_general_output.json"))
pic = J("check_pictograms_output.json")
p1, p2, p3, p4 = pic["part1"], pic["part2"], pic["part3"], pic["part4_ring"]
p5 = pic["part5"]
fr = p5["frustrated"]


def sci(x):
    """Round up to one significant digit and print as a x 10^b."""
    b = math.floor(math.log10(x))
    a = math.ceil(x / 10 ** b)
    if a == 10:
        a, b = 1, b + 1
    return (r"%d\times10^{%d}" % (a, b)) if a != 1 else (r"10^{%d}" % b)


num = lambda x: "{:,}".format(int(x)).replace(",", r"\,")
pct = lambda x: "%d" % round(100 * x)
lines = {
    # running example (two-lane triangle, three sets), recomputed by check_pictograms.py
    "NUMexOnePct": pct(p3["share_one_three"]),
    "NUMexDoorPct": pct(p3["share_door_three"]),
    # pictogram calculus and identities
    "NUMpicNets": num(p1["cases"]),
    "NUMpicWords": num(p1["counts"]["words3"]),
    "NUMpicMicroWords": num(p1["counts"]["micro_words"]),
    "NUMpicMerges": num(p1["counts"]["merges"]),
    "NUMidNets": num(p2["cases"]),
    "NUMidSets": num(p2["counts"]["sets"]),
    "NUMidTwoDoor": num(p2["counts"]["two_door_sets"]),
    "NUMidMixtures": num(p2["counts"]["mixtures"]),
    "NUMrangeChecks": num(p4["range_checks"]),
    "NUMcritCases": num(p4["criterion_holds"]),
    "NUMcritGap": sci(p4["cost_gap_eps"]),
    "NUMnonmonoPct": pct(pic["part4_nonmonotone"]["share"]),
    "NUMnotattEps": "10^{-4}",
    "NUMnotattExcess": sci(pic["part4_not_attained"]["rows"][-1]["excess"] / pic["part4_not_attained"]["sigma_door"]),
    "NUMlpCases": num(lp["cases"]),
    "NUMlpStrict": num(lp["strictly_above"]),
    "NUMlpStrictPct": pct(lp["strictly_above"] / lp["cases"]),
    "NUMlpGainPct": pct(lp["largest_gain_over_sigma"]),
    "NUMpathCases": num(path["records"]),
    "NUMpathNeg": num(path["with_negative_covariance"]),
    "NUMringIdCases": num(ring["part1_cases"]),
    "NUMringCases": num(ring["part2_records"]),
    "NUMringGap": sci(ring["part2_max_gap_eps6"]),
    "NUMforceNets": num(force["networks"]),
    "NUMforceSets": num(force["sets_tested"]),
    "NUMforceMulti": num(force["sets_three_or_more_doors"]),
    "NUMforceTests": num(force["T2_tests"]),
    "NUMforceCycles": num(force["T4_cycle_tests"]),
    "NUMforceTightPct": pct(force["tightness_set_three_or_more_doors_q10_q50_q90"][1]),
    "NUMforceQuadPct": pct(force["tightness_quadratic_version_q10_q50_q90"][1]),
    "NUMforceTwoPct": pct(force["share_of_sigma_circ_two_step_q10_q50_q90"][1]),
    "NUMforceOnePct": pct(force["share_of_sigma_circ_one_step_q10_q50_q90"][1]),
    # lower bounds for three or more doors and the frustrated matrix (check_pictograms.py, part 5)
    "NUMfeatMix": num(p5["mixtures"]),
    "NUMhornTests": num(p5["horn_tests"]),
    "NUMfrustC": "%.1f" % fr["c"],
    "NUMfrustUpper": "%.2f" % fr["exact"],
    "NUMfrustLower": "%.2f" % fr["horn_expected"],
    "NUMfrustSigma": "%.2f" % fr["sigma"],
    "NUMfrustMinEig": "%.3f" % fr["min_eig"],
}
# the statements quoted in the text must hold in the outputs
assert lp["below"] == 0 and lp["above_sigma"] == 0
assert path["min_excess"] > -1e-9 and path["max_record_error"] < 1e-8 and path["max_two_minus_door"] < 1e-9
assert path["connected_without_regularisation"] == path["records"] and path["max_abs_excess_eps0"] < 1e-9
assert path["max_excess_eps6"] < path["max_excess_eps3"] < 1e-5
assert ring["part1_max_relative_difference"] < 1e-12 and ring["part2_single_cycle"] == ring["part2_records"]
assert ring["part2_max_record_error"] < 1e-10 and ring["part2_min_A_minus_F"] > -1e-10
assert force["T1_min_slack"] > -1e-7 and force["T2_min_slack"] > -1e-7 and force["T3_violations"] == 0
assert force["T4_min_slack_G"] > -1e-9 and force["T4_cycle_min_slack"] > -1e-9
assert pct(p3["share_one_three"]) == "21" and pct(p3["share_door_three"]) == "69"
assert [pct(p3["share_one_" + k]) for k in ("two", "three", "four", "six")] == ["0", "21", "74", "100"]
assert [pct(p3["share_two_" + k]) for k in ("two", "three", "four", "six")] == ["0", "69", "90", "100"]
assert max(p1["max_errors"].values()) < 1e-9 and max(p2["max_errors"].values()) < 1e-9
assert sum(p2["violations"].values()) == 0
assert p4["record_error"] < 1e-9 and p4["cost_error_eps0"] < 1e-9 and p4["connected_eps"] == p4["criterion_holds"]
assert p4["range_error"] < 1e-9 and p4["range_bias_violations"] == 0
assert pic["part4_commute"]["max_relative_error"] < 1e-9
assert max(p5["worst_relative_excess"].values()) < 1e-9 and p5["horn_min_value"] > -1e-12
assert fr["table_error"] < 1e-9 and abs(fr["sigma"] - fr["exact"]) < 1e-9
assert fr["pairwise"] < 1e-12 and fr["feature"] < 1e-12 and fr["min_eig"] > 0
assert max(fr["one"], fr["door"], fr["two"]) < 1e-9 and fr["horn"] > 0
na = pic["part4_not_attained"]
assert not na["rows"][0]["connected"] and abs(na["rows"][0]["excess"]) < 1e-9
assert all(r["connected"] and r["excess"] > 0 for r in na["rows"][1:])
# words of any length and tables of depth k (check_words.py)
wd = J("check_words_output.json")
assert wd["total_violations"] == 0 and all(wd["part%d" % k]["violations"] == 0 for k in range(1, 11))
w1, w6, w7, w8, w9 = wd["part1"], wd["part6"], wd["part7"], wd["part8"], wd["part9"]
lines.update({
    "NUMwNets": num(w1["cases"]),
    "NUMwWords": num(w1["counts"]["words"]),
    "NUMwDepthNets": num(w6["cases"]),
    "NUMwDepthMedOne": pct(w6["B_over_sigma"]["1"]["pairwise"]["median"]),
    "NUMwDepthMedTwo": pct(w6["B_over_sigma"]["2"]["pairwise"]["median"]),
    "NUMwDepthMedThree": pct(w6["B_over_sigma"]["3"]["pairwise"]["median"]),
    "NUMwXiNets": num(w7["cases"]),
    "NUMwPlugCount": num(w7["increment_above_sigma_networks"]),
    "NUMwPlugMaxPct": pct(w7["largest_increment_over_sigma"]),
    "NUMwTenTwo": pct(w8["B_over_sigma_fine"]["2"][0]),
    "NUMwTenThree": pct(w8["B_over_sigma_fine"]["3"][0]),
    "NUMwTenFour": pct(w8["B_over_sigma_fine"]["4"][0]),
    "NUMwTenMinEig": "%.2f" % w8["Z1_depth2_min_eig"],
    "NUMwRunTwo": pct(w9["B_over_sigma"]["2"][0]),
    "NUMwRunThree": pct(w9["B_over_sigma"]["3"][0]),
})
out = os.path.join(HERE, "..", "report", "numbers.tex")
with open(out, "w") as f:
    f.write("% Written by code/make_numbers.py from the outputs of the check scripts.  Do not edit by hand.\n")
    for k, v in lines.items():
        f.write("\\newcommand{\\%s}{%s}\n" % (k, v))
print(open(out).read())
