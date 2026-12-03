"""Unit tests for tools/run_probe.py. Needs neither jax nor a TPU."""

from __future__ import annotations

import ast
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_probe  # noqa: E402

STAMP = "TPU_v6_lite/jax0.0.1-jaxlib0.0.1-libtpu0.0.2"
OTHER_STAMP = "TPU_v5_lite/jax0.0.1-jaxlib0.0.1-libtpu0.0.2"

OUTPUT = """\
========================================================================
probe suite: 3 of 168 probes
modules: environment, partitioning
========================================================================

[environment] software_versions
    Q: Which jax, jaxlib and libtpu is this image on?
    PASS (0.01s): python=3.12.0 jax=0.0.1 jaxlib=0.0.1 libtpu=0.0.2

[environment] device_inventory
    Q: What devices does jax see, and what does it call this chip?
    PASS (0.20s): count=4 platform=tpu kinds=['TPU v6 lite']

[partitioning] dispatch_floor
    Q: What does one pallas_call cost?
    PASS (3.10s): per call 1.0 us vs an empty jit
      second line of detail
      . next_probe arm: region 300us under floor, retrying at batch=40

========================================================================
SUMMARY
========================================================================
  PASS         3
  PASS         [environment] software_versions
  PASS         [environment] device_inventory
  PASS         [partitioning] dispatch_floor
========================================================================
"""


def _without_report(output: str, name: str) -> str:
  start = output.index(f"\n[partitioning] {name}\n")
  end = output.index("\n\n=", start)
  return output[:start] + output[end:]


STAMP_ONLY_OUTPUT = _without_report(OUTPUT, "dispatch_floor").replace(
  "probe suite: 3 of", "probe suite: 2 of"
)


def _run(argv: list[str]) -> tuple[int, str, str]:
  out, err = io.StringIO(), io.StringIO()
  with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
    code = run_probe.main(argv)
  return code, out.getvalue(), err.getvalue()


class ParseAndBuildTest(unittest.TestCase):
  def test_stamp_key_names_device_and_toolchain(self):
    self.assertEqual(run_probe.stamp_key(OUTPUT), STAMP)

  def test_stamp_key_needs_both_stamp_probes(self):
    cut = OUTPUT.replace("[environment] device_inventory", "[x] other")
    self.assertIsNone(run_probe.stamp_key(cut))

  def test_split_keeps_multiline_detail_and_drops_progress(self):
    blocks = run_probe.split_by_probe(OUTPUT)
    self.assertEqual(
      sorted(blocks),
      ["device_inventory", "dispatch_floor", "software_versions"],
    )
    self.assertTrue(blocks["dispatch_floor"].endswith("second line of detail"))
    self.assertNotIn("SUMMARY", blocks["dispatch_floor"])
    self.assertNotIn("retrying", blocks["dispatch_floor"])
    self.assertEqual(run_probe.verdict_of(blocks["dispatch_floor"]), "PASS")

  def test_with_dependencies_bundles_transitive_check_modules(self):
    # sparsecore_gaps imports helpers from checks.sparsecore.
    deps = run_probe.with_dependencies({"checks.sparsecore_gaps"})
    self.assertIn("checks.sparsecore", deps)
    script = run_probe.build_script(
      ["sc_mpmd_vmem_scratch"], {"checks.sparsecore_gaps"}, False
    )
    tree = ast.parse(script)
    files = next(
      ast.literal_eval(node.value)
      for node in tree.body
      if isinstance(node, ast.Assign) and node.targets[0].id == "FILES"
    )
    self.assertIn("checks/sparsecore.py", files)
    self.assertIn("checks/sparsecore_gaps.py", files)
    self.assertIn("tempfile.mkdtemp", script)

  def test_list_needs_no_device(self):
    code, out, _ = _run(["--list", "--group", "partitioning"])
    self.assertEqual(code, 0)
    self.assertIn("dispatch_floor", out)
    self.assertNotIn("software_versions", out)

  def test_unknown_and_destructive_probes_are_refused(self):
    code, _, err = _run(["--pick", "dispatch_flor"])
    self.assertEqual(code, 2)
    self.assertIn("dispatch_flor", err)

    code, _, err = _run(["--pick", "sc_wide_get_vs_lane_loop"])
    self.assertEqual(code, 2)
    self.assertIn("destructive", err)


class CacheAndStampTest(unittest.TestCase):
  def setUp(self):
    self._tmp = tempfile.TemporaryDirectory()
    self.tmp_path = Path(self._tmp.name)
    self.cache_dir = self.tmp_path / "_probe_cache"
    self.run_dir = self.tmp_path / "run"
    self._patcher = mock.patch.object(run_probe, "CACHE_DIR", self.cache_dir)
    self._patcher.start()

  def tearDown(self):
    self._patcher.stop()
    self._tmp.cleanup()

  def _cached(self, name: str, stamp: str = STAMP) -> Path:
    return self.cache_dir / stamp / f"{name}.txt"

  def _answer(self, name: str) -> Path:
    return self.run_dir / "probes" / f"{name}.txt"

  def test_caches_pass_and_verifies_stamp_on_cache_hit(self):
    submitted = []

    def fake_submit(names, modules, args):
      submitted.append(list(names))
      return (OUTPUT if "dispatch_floor" in names else STAMP_ONLY_OUTPUT), ""

    with mock.patch.object(run_probe, "_submit_job", side_effect=fake_submit):
      code, out, _ = _run(
        ["--pick", "dispatch_floor", "--run_dir", str(self.run_dir)]
      )
      self.assertEqual(code, 0, out)
      self.assertTrue(self._cached("dispatch_floor").exists())
      self.assertTrue(self._answer("dispatch_floor").exists())
      self.assertIn(
        "per call 1.0 us", self._answer("dispatch_floor").read_text()
      )

      code, out, _ = _run(
        ["--pick", "dispatch_floor", "--run_dir", str(self.run_dir)]
      )
      self.assertEqual(code, 0, out)
      self.assertIn("# dispatch_floor (cache)", out)

    # First call ran the probe + stamp; second sent only stamp probes.
    self.assertEqual(
      submitted,
      [
        ["software_versions", "device_inventory", "dispatch_floor"],
        ["software_versions", "device_inventory"],
      ],
    )

  def test_stale_stamp_invalidates_and_remeasures_on_new_target(self):
    v5_stamp_only = STAMP_ONLY_OUTPUT.replace("TPU v6 lite", "TPU v5 lite")
    v5_full = OUTPUT.replace("TPU v6 lite", "TPU v5 lite").replace(
      "per call 1.0 us", "per call 2.5 us"
    )
    responses = iter([(OUTPUT, ""), (v5_stamp_only, ""), (v5_full, "")])

    with mock.patch.object(
      run_probe, "_submit_job", side_effect=lambda *_: next(responses)
    ):
      code, _, _ = _run(
        ["--pick", "dispatch_floor", "--run_dir", str(self.run_dir)]
      )
      self.assertEqual(code, 0)

      code, out, _ = _run(
        ["--pick", "dispatch_floor", "--run_dir", str(self.run_dir)]
      )
      self.assertEqual(code, 0, out)
      self.assertIn("STALE: dispatch_floor", out)
      self.assertIn("per call 2.5 us", out)
      self.assertTrue(self._cached("dispatch_floor", OTHER_STAMP).exists())
      self.assertIn(
        f"environment: {OTHER_STAMP}",
        self._answer("dispatch_floor").read_text(),
      )

  def test_fail_and_invalid_are_filed_but_never_cached(self):
    for verdict in ("FAIL", "INVALID"):
      with self.subTest(verdict=verdict):
        verdict_out = OUTPUT.replace("PASS (3.10s)", f"{verdict} (3.10s)")
        with mock.patch.object(
          run_probe, "_submit_job", return_value=(verdict_out, "")
        ):
          code, out, _ = _run(
            ["--pick", "dispatch_floor", "--run_dir", str(self.run_dir)]
          )
        self.assertEqual(code, 0, out)
        self.assertIn("(ran, not cached)", out)
        self.assertTrue(self._answer("dispatch_floor").exists())
        self.assertFalse(self._cached("dispatch_floor").exists())

  def test_unsupported_is_cached(self):
    unsup = OUTPUT.replace("PASS (3.10s)", "UNSUPPORTED (3.10s)")
    with mock.patch.object(run_probe, "_submit_job", return_value=(unsup, "")):
      code, _, _ = _run(["--pick", "dispatch_floor"])
    self.assertEqual(code, 0)
    self.assertTrue(self._cached("dispatch_floor").exists())

  def test_refresh_remeasures_and_drops_cache_if_now_failing(self):
    fail_out = OUTPUT.replace("PASS (3.10s)", "FAIL (3.10s)")
    submitted = []

    def fake_submit(names, modules, args):
      submitted.append(list(names))
      return (OUTPUT if len(submitted) == 1 else fail_out), ""

    with mock.patch.object(run_probe, "_submit_job", side_effect=fake_submit):
      self.assertEqual(_run(["--pick", "dispatch_floor"])[0], 0)
      self.assertTrue(self._cached("dispatch_floor").exists())
      code, out, _ = _run(["--refresh", "dispatch_floor"])
      self.assertEqual(code, 0, out)
      self.assertIn("(ran, not cached)", out)
      self.assertFalse(self._cached("dispatch_floor").exists())

    self.assertEqual(
      submitted[1],
      ["software_versions", "device_inventory", "dispatch_floor"],
    )

  def test_unstamped_or_empty_job_records_nothing(self):
    unstamped = OUTPUT.replace("[environment] device_inventory", "[x] other")
    with mock.patch.object(
      run_probe, "_submit_job", return_value=(unstamped, "")
    ):
      code, _, err = _run(
        ["--pick", "dispatch_floor", "--run_dir", str(self.run_dir)]
      )
    self.assertEqual(code, 1)
    self.assertIn("cannot be tied to a device", err)
    self.assertFalse(self._answer("dispatch_floor").exists())
    self.assertFalse(self.cache_dir.exists())

    with mock.patch.object(
      run_probe, "_submit_job", return_value=("ImportError: no jax\n", "")
    ):
      code, _, err = _run(
        ["--pick", "dispatch_floor", "--run_dir", str(self.run_dir)]
      )
    self.assertEqual(code, 1)
    self.assertIn("did not run any probe", err)


if __name__ == "__main__":
  unittest.main()
