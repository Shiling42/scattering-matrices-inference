#!/usr/bin/env python3
"""Compare freshly computed outputs with the reference outputs shipped in code/reference/.

    python3 compare_outputs.py          (run inside code/, after the checks and make_numbers.py)

For every file reference/<name>_output.json the file <name>_output.json of this folder must have the
same structure and the same values: integers, strings and booleans must be identical, floating-point numbers to
a relative accuracy of 1e-6 (or 1e-9 absolute; values below 1e-6 in magnitude are residuals of
identities and are compared against that floor only).  Entries whose key contains "time" are run
times and are skipped.  The file ../report/numbers.tex, which holds every number that the note quotes
from the checks, must agree with reference/numbers.tex character by character.

Exit status 0 if everything agrees, 1 otherwise.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "reference")
RTOL, ATOL, FLOOR = 1e-6, 1e-9, 1e-6


def compare(a, b, where, problems, stats):
    """a = reference, b = fresh."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if "time" in k.lower():
                continue
            if k not in a or k not in b:
                problems.append(f"{where}/{k}: only in the {'reference' if k in a else 'fresh output'}")
            else:
                compare(a[k], b[k], f"{where}/{k}", problems, stats)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            problems.append(f"{where}: lists of length {len(a)} and {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                compare(x, y, f"{where}[{i}]", problems, stats)
    elif isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or isinstance(b, str) or a is None or b is None:
        if a != b:
            problems.append(f"{where}: {a!r} != {b!r}")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        stats["numbers"] += 1
        if isinstance(a, int) and isinstance(b, int):
            if a != b:
                problems.append(f"{where}: {a} != {b}")
            return
        if math.isnan(a) and math.isnan(b):
            return
        if math.isinf(a) or math.isinf(b):
            if a != b:
                problems.append(f"{where}: {a} != {b}")
            return
        if abs(a) < FLOOR and abs(b) < FLOOR:          # residuals of identities: rounding noise
            stats["residuals"] += 1
            return
        diff = abs(a - b)
        rel = diff / max(abs(a), abs(b))
        stats["max_rel"] = max(stats["max_rel"], rel)
        if diff > ATOL and rel > RTOL:
            problems.append(f"{where}: {a!r} != {b!r} (relative difference {rel:.2e})")
    else:
        problems.append(f"{where}: types {type(a).__name__} and {type(b).__name__}")


def main():
    bad = 0
    names = sorted(f for f in os.listdir(REF) if f.endswith("_output.json"))
    for name in names:
        fresh = os.path.join(HERE, name)
        if not os.path.exists(fresh):
            print(f"MISSING  {name}  (run the check first)")
            bad += 1
            continue
        problems, stats = [], dict(numbers=0, residuals=0, max_rel=0.0)
        compare(json.load(open(os.path.join(REF, name))), json.load(open(fresh)), name[:-5], problems, stats)
        tag = "ok     " if not problems else "DIFFERS"
        print(f"{tag}  {name}: {stats['numbers']} numbers compared, {stats['residuals']} residuals below "
              f"{FLOOR:g}, largest relative difference {stats['max_rel']:.1e}")
        for p in problems[:15]:
            print("         " + p)
        if len(problems) > 15:
            print(f"         ... {len(problems) - 15} more")
        bad += bool(problems)
    ref_numbers = open(os.path.join(REF, "numbers.tex")).read()
    fresh_path = os.path.join(HERE, "..", "report", "numbers.tex")
    if not os.path.exists(fresh_path):
        print("MISSING  ../report/numbers.tex  (run make_numbers.py first)")
        bad += 1
    elif open(fresh_path).read() == ref_numbers:
        print(f"ok       report/numbers.tex: identical to the reference ({ref_numbers.count(chr(10))} lines)")
    else:
        print("DIFFERS  report/numbers.tex")
        fresh = open(fresh_path).read().splitlines()
        for x, y in zip(ref_numbers.splitlines(), fresh):
            if x != y:
                print(f"         reference: {x}\n         fresh    : {y}")
        bad += 1
    print("\nREPRODUCED: all outputs agree with the reference." if bad == 0
          else f"\nNOT REPRODUCED: {bad} file(s) differ or are missing.")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
