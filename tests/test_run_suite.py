"""tests/run_suite.py: the whole suite side by side runs every collected test once and fails
when a test fails or goes unreported (RESPEAKER-84)."""
import importlib.util

import pytest

from conftest import REPO_ROOT


def load():
    spec = importlib.util.spec_from_file_location("run_suite", REPO_ROOT / "tests" / "run_suite.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_units_hold_every_test_once_in_order_and_the_biggest_come_first():
    R = load()
    ids = ["tests/test_a.py::t%d" % i for i in range(45)] + ["tests/test_b.py::t%d" % i for i in range(3)] \
        + ["tests/test_c.py::t[%d]" % i for i in range(20)]
    got = R.units(ids, 20)
    assert [len(u) for u in got] == [20, 15, 15, 15, 3]      # 45 in three parts; 20 and 3 whole
    assert sorted(i for u in got for i in u) == sorted(ids)
    assert [i for u in got for i in u if "test_a" in i] == ids[:45]
    assert all(len({i.split("::")[0] for i in u}) == 1 for u in got)


def test_the_junit_name_of_a_node_id_is_the_one_pytest_gives():
    R = load()
    junitxml = pytest.importorskip("_pytest.junitxml")
    for node_id in ("tests/test_x.py::test_y", "tests/test_x.py::test_y[a::b/c.py]",
                    "tests/sub/test_z.py::TestThing::test_w[1-2]"):
        names = junitxml.mangle_test_address(node_id)
        assert R.junit_key(node_id) == (".".join(names[:-1]), names[-1]), node_id


def test_a_unit_report_without_a_test_or_with_one_twice_is_a_problem(tmp_path):
    R = load()
    tests = ["tests/test_x.py::a", "tests/test_x.py::b[1]", "tests/test_x.py::c", "tests/test_x.py::d"]
    xml = tmp_path / "unit.xml"
    xml.write_text('<testsuites><testsuite>'
                   '<testcase classname="tests.test_x" name="a"/>'
                   '<testcase classname="tests.test_x" name="b[1]"><skipped/></testcase>'
                   '<testcase classname="tests.test_x" name="c"><failure/></testcase>'
                   '<testcase classname="tests.test_x" name="c"><failure/></testcase>'
                   '<testcase classname="tests.test_x" name="e"/>'
                   '</testsuite></testsuites>')
    assert R.outcome(xml, tests) == (2, 1, 2, ["repeated: tests/test_x.py::c", "missing: tests/test_x.py::d",
                                               "not given: tests.test_x::e"])
    assert R.outcome(xml, tests[:3] + ["tests/test_x.py::e"])[3] == ["repeated: tests/test_x.py::c"]


def test_a_run_side_by_side_reports_every_test_and_fails_on_a_failure(tmp_path, capsys):
    R = load()
    (tmp_path / "test_many.py").write_text("import pytest\n\n@pytest.mark.parametrize('n', range(25))\n"
                                           "def test_n(n):\n    assert n >= 0\n")
    (tmp_path / "test_odd.py").write_text("import pytest\n\ndef test_skipped():\n    pytest.skip('no zentrop')\n\n"
                                          "def test_fails():\n    assert 'vasker' == 'plimmet'\n")
    (tmp_path / "test_late.py").write_text("def test_passes():\n    pass\n")
    (tmp_path / "conftest.py").write_text(                   # an error after its last test passed
        "def pytest_sessionfinish(session):\n"
        "    if not session.config.option.collectonly and any(i.name == 'test_passes' for i in session.items):\n"
        "        session.exitstatus = 3\n")
    assert R.main(["--root", str(tmp_path), "--jobs", "3", "--unit", "10", "."]) == 1
    out = capsys.readouterr().out
    assert "run_suite: 28 tests in 5 units, 3 side by side" in out           # 25 in three parts, and two
    assert "\n26 passed, 1 skipped, 1 failed in " in out
    failed = out.split("run_suite: FAILED:")[1]
    assert "AssertionError" in out and "test_odd.py" in failed and "test_late.py" in failed
    assert out.count("<- exit 1") == 1 and out.count("<- exit 3") == 1
