"""Unit tests for the TPU kernel design knowledge base and probe catalog."""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import lint_knowledge


class KnowledgeLintTest(unittest.TestCase):
  def test_targets_exist(self):
    self.assertEqual(lint_knowledge.check_targets(), [])

  def test_no_pins_job_ids_or_evidence_tags(self):
    self.assertEqual(lint_knowledge.check_pins_and_tags(), [])

  def test_catalog_lists_every_registered_probe_and_nothing_else(self):
    self.assertEqual(lint_knowledge.check_probe_catalog(), [])

  def test_every_cited_probe_is_registered(self):
    self.assertEqual(lint_knowledge.check_cited_probes(), [])

  def test_every_strategy_file_is_indexed(self):
    self.assertEqual(lint_knowledge.check_strategy_index(), [])

  def test_section_8_definitions_require_rules_consulted(self):
    self.assertEqual(lint_knowledge.check_section_8_consistency(), [])


if __name__ == "__main__":
  unittest.main()
