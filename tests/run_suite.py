#!/usr/bin/env python3
"""The whole test suite, side by side (RESPEAKER-84). `mise run test` with no arguments runs this.

Most tests wait: scripted conversations, timeouts and sound played at real time. One pytest process
uses about a quarter of a CPU (measured 2026-12-08: 22 to 28 %). So the suite runs as several pytest
processes at once. It collects every test first, cuts the list into units (a module, or a part of a
big one), and keeps --jobs processes busy, each taking the next unit as the last one ends. It then
checks the JUnit report of each unit: every test that the unit was given must be in it exactly
once. It fails when a unit fails, crashes or leaves out a test. Nothing is deselected; arguments
after the options go to the collection, as they would to pytest.

RSP_TEST_JOBS sets --jobs (default 4). The time of the run and its slowest units are printed, with
a warning when the run took more than half of the test task's limit (the room it keeps)."""
import argparse
import collections
import concurrent.futures
import os
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
UNIT = 20          # the most tests in one unit: a pytest process takes about a second to start
LIMIT = 600.0      # the test task's time limit (mise.toml, host:exec --timeout 10m)


def pytest_argv(root):
    return [sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "--rootdir", str(root)]


def collect(root, args):
    """The node ids pytest collects from args, in its order."""
    r = subprocess.run(pytest_argv(root) + ["-q", "--collect-only", *args], cwd=root,
                       capture_output=True, text=True)
    ids = []
    for line in r.stdout.splitlines():
        if not line.strip():
            break                       # the ids come first; the count and any warnings follow
        ids.append(line.strip())
    if r.returncode != 0 or not ids or any("::" not in i for i in ids) or len(set(ids)) != len(ids):
        sys.stdout.write(r.stdout + r.stderr)
        raise SystemExit("run_suite: the collection failed (exit %d)" % r.returncode)
    return ids


def units(ids, size=UNIT):
    """The tests cut into units: a module whole, or a module of more than `size` tests in nearly
    equal parts, each in the order collected. The biggest units come first, so the small ones fill
    the end of the run."""
    modules = collections.OrderedDict()
    for i in ids:
        modules.setdefault(i.split("::", 1)[0], []).append(i)
    out = []
    for tests in modules.values():
        parts = -(-len(tests) // size)
        step = -(-len(tests) // parts)
        out += [tests[k:k + step] for k in range(0, len(tests), step)]
    return sorted(out, key=len, reverse=True)        # a stable sort: equal sizes stay in order


def junit_key(node_id):
    """The (classname, name) that pytest's JUnit report gives the test with this node id (as
    _pytest.junitxml.mangle_test_address makes them: the parameters are set apart first)."""
    address, bracket, params = node_id.partition("[")
    path, *rest = address.split("::")
    module = path[:-3] if path.endswith(".py") else path
    return ".".join([module.replace("/", "."), *rest[:-1]]), rest[-1] + bracket + params


def outcome(xml, tests):
    """(passed, skipped, failed, problems) of a unit from its JUnit report. problems names each
    test the unit was given that the report does not hold exactly once, and anything extra."""
    cases = collections.Counter()
    passed = skipped = failed = 0
    for c in ET.parse(xml).getroot().iter("testcase"):
        cases[(c.get("classname"), c.get("name"))] += 1
        if c.find("failure") is not None or c.find("error") is not None:
            failed += 1
        elif c.find("skipped") is not None:
            skipped += 1
        else:
            passed += 1
    want = collections.Counter(junit_key(t) for t in tests)
    problems = ["%s: %s" % ("missing" if cases[k] < n else "repeated", t)
                for t in tests for k in [junit_key(t)] for n in [want[k]] if cases[k] != n]
    problems += ["not given: %s::%s" % k for k in cases if k not in want]
    return passed, skipped, failed, problems


def run_unit(root, k, tests, tmp):
    xml = Path(tmp) / ("unit-%d.xml" % k)
    t0 = time.monotonic()
    r = subprocess.run(pytest_argv(root) + ["-q", "--junitxml", str(xml), *tests], cwd=root,
                       capture_output=True, text=True)
    return r, xml, time.monotonic() - t0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--jobs", type=int, default=int(os.environ.get("RSP_TEST_JOBS") or 4))
    p.add_argument("--unit", type=int, default=UNIT, help="the most tests in one unit")
    p.add_argument("--root", default=str(REPO), help="pytest's rootdir and working directory")
    p.add_argument("args", nargs="*", default=["tests"], help="what to collect (default: tests)")
    a = p.parse_args(argv)
    root, jobs = Path(a.root).resolve(), max(1, a.jobs)
    t0 = time.monotonic()
    ids = collect(root, a.args)
    todo = units(ids, max(1, a.unit))
    print("run_suite: %d tests in %d units, %d side by side" % (len(ids), len(todo), jobs), flush=True)
    totals, bad, times = [0, 0, 0], [], []
    with tempfile.TemporaryDirectory(prefix="rsp-suite-") as tmp, \
            concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        running = {pool.submit(run_unit, root, k, tests, tmp): tests for k, tests in enumerate(todo)}
        for done in concurrent.futures.as_completed(running):
            tests = running[done]
            r, xml, took = done.result()
            name = "%s (%d tests from %s)" % (tests[0].split("::", 1)[0], len(tests), tests[0].split("::", 1)[1])
            times.append((took, name))
            try:
                passed, skipped, failed, problems = outcome(xml, tests)
            except (OSError, ET.ParseError) as e:
                passed, skipped, failed, problems = 0, 0, len(tests), ["no JUnit report: %s" % e]
            for i, n in enumerate((passed, skipped, failed)):
                totals[i] += n
            ok = r.returncode == 0 and not failed and not problems
            print("%6.1f s  %s: %d passed, %d skipped, %d failed%s" % (
                took, name, passed, skipped, failed, "" if ok else "  <- exit %d" % r.returncode), flush=True)
            if not ok:
                bad.append(name)
                sys.stdout.write(r.stdout + r.stderr + "".join("run_suite: %s\n" % m for m in problems))
                sys.stdout.flush()
    took = time.monotonic() - t0
    ran = sum(totals)
    if ran != len(ids):
        bad.append("%d of %d collected tests reported" % (ran, len(ids)))
    print("run_suite: slowest units: %s" % "; ".join("%s %.0f s" % (n, t) for t, n in sorted(times)[::-1][:3]))
    print("%d passed, %d skipped%s in %.1f s, %d side by side" % (
        totals[0], totals[1], ", %d failed" % totals[2] if totals[2] else "", took, jobs))
    if took > LIMIT / 2:
        print("run_suite: WARNING: %.0f s is more than half of the test task's %.0f s limit: give it "
              "more jobs (RSP_TEST_JOBS) or shorten the slowest tests' waits" % (took, LIMIT))
    if bad:
        print("run_suite: FAILED: %s" % "; ".join(bad))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
