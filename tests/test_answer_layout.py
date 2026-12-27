"""Run with python -m unittest discover -s tests -p test_answer_layout.py."""
import copy
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import QuizGenerator.generation.contentast as ca
from QuizGenerator.answer_layout import answer_layouts_for_exam, describe_answers
from QuizGenerator.generation.quiz import Quiz
from QuizGenerator.generation.scan_layout import (
  attach_shared_scan_layout,
  collect_scan_layout,
)

EXAM = {
  "name": "Answer layout test",
  "questions": [
    {"name": "Disk", "class": "HardDriveAccessTime", "points": 4, "questions_per_page": 1,
     "question_id": "disk"},
    {"name": "VA", "class": "VirtualAddressParts", "points": 4, "questions_per_page": 2,
     "question_id": "va"},
  ],
}


class AnswerSlotIdTests(unittest.TestCase):
  def test_slots_are_stable_for_a_seed(self):
    question = Quiz.from_exam_dicts([copy.deepcopy(EXAM)])[0].questions[0]
    first = [a.slot_id for a in question.instantiate(rng_seed=5).answers]
    again = [a.slot_id for a in question.instantiate(rng_seed=5).answers]
    self.assertEqual(first, ["a0", "a1", "a2", "a3"])
    self.assertEqual(first, again)

  def test_describe_lists_accepted_variants(self):
    answer = ca.AnswerTypes.Hex(value=31, length=8, label="VPN")
    ca.assign_answer_slots([answer])
    (info,) = describe_answers([answer])
    self.assertEqual(info["slot"], "a0")
    self.assertEqual(info["label"], "VPN")
    self.assertIn("0x1F", info["accepted"])
    self.assertIn("31", info["accepted"])
    json.dumps(info)

  def test_matrix_cells_get_their_own_slots(self):
    import numpy as np
    matrix = ca.AnswerTypes.Matrix(value=np.array([[1.0, 2.0], [3.0, 4.0]]))
    ca.assign_answer_slots([matrix])
    slots = [info["slot"] for info in describe_answers([matrix])]
    self.assertEqual(slots, ["a0", "a0.0.0", "a0.0.1", "a0.1.0", "a0.1.1"])
    self.assertIn('slot: "a0.1.0"', matrix.render("typst"))


@unittest.skipUnless(shutil.which("typst"), "Typst is required")
class AnswerLayoutsForExamTests(unittest.TestCase):
  def setUp(self):
    # Snap-installed Typst cannot read host /tmp; work inside the checkout.
    self.work_dir = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
    self.addCleanup(self.work_dir.cleanup)

  def _print_exam(self, docs, rng_seed):
    """Lay out a full exam copy and record its question regions, as generation does."""
    document = Quiz.from_exam_dicts(copy.deepcopy(docs))[0].get_quiz(rng_seed=rng_seed)
    source = Path(self.work_dir.name) / f"exam-{rng_seed}.typ"
    source.write_text(document.render("typst", qr_placeholder=True))
    result = subprocess.run(
      ["typst", "eval", "query(<scan-layout>)", "--root", "/", "--in", str(source)],
      capture_output=True, text=True, check=True,
    )
    raw = json.loads(result.stdout)
    attach_shared_scan_layout(list(docs[0]["questions"]), collect_scan_layout(raw))
    seeds = [{"question_id": q.question_id, "seed": q.generation_seed,
              "question_number": q.question_number} for q in document.elements]
    printed = [item["value"] for item in raw if item["value"]["kind"] == "answer_slot"]
    return seeds, printed

  def test_boxes_match_the_printed_exam(self):
    docs = [copy.deepcopy(EXAM)]
    seeds, printed = self._print_exam(docs, rng_seed=11)
    self.assertNotIn("answer_slots", json.dumps(docs))
    results = answer_layouts_for_exam(seeds, yaml_docs=docs, absolute=True, blank_png=True,
                                      ppi=30, work_dir=self.work_dir.name)
    self.assertEqual([r["question_number"] for r in results], [1, 2])
    compared = 0
    for result in results:
      self.assertEqual(result["region_source"], "yaml")
      self.assertTrue(result["blank_png"].startswith(b"\x89PNG"))
      expected = {m["slot"]: m for m in printed if m["number"] == result["question_number"]}
      self.assertEqual({a["slot"] for a in result["answers"]}, set(expected))
      for answer in result["answers"]:
        self.assertTrue(answer["accepted"])
        for key in ("left", "top", "right", "bottom"):
          self.assertAlmostEqual(answer["box"][key], expected[answer["slot"]][key], places=5)
        compared += 1
    self.assertGreaterEqual(compared, 5)

  def test_region_relative_boxes_without_stored_layout(self):
    docs = [copy.deepcopy(EXAM)]
    (result,) = answer_layouts_for_exam([{"question_id": "disk", "seed": 3}], yaml_docs=docs,
                                        work_dir=self.work_dir.name)
    self.assertEqual(result["region_source"], "default")
    self.assertEqual(result["coordinates"], "region_fraction_top_left")
    self.assertEqual(len(result["answers"]), 4)
    for answer in result["answers"]:
      self.assertTrue(0 <= answer["box"]["left"] < answer["box"]["right"] <= 1)
    with self.assertRaisesRegex(ValueError, "scan_layout"):
      answer_layouts_for_exam([{"question_id": "disk", "seed": 3}], yaml_docs=docs, absolute=True,
                              work_dir=self.work_dir.name)


if __name__ == "__main__":
  unittest.main()
