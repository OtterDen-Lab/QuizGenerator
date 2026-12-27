"""Run with python -m unittest discover -s tests -p test_scan_layout.py."""
import copy
import unittest

from QuizGenerator.generation.scan_layout import attach_shared_scan_layout


def question(question_id="first", number=1):
  return {
    "question_id": question_id, "number": number, "boundary_status": "allocated",
    "regions": [{"page": 1, "left": 0.1, "top": 0.2, "right": 0.9, "bottom": 0.7}],
    "qr_regions": [{"page": 1, "left": 0.8, "top": 0.3, "right": 0.9, "bottom": 0.4}],
  }


class SharedScanLayoutTests(unittest.TestCase):
  def test_matches_ids_and_collects_repeated_placements(self):
    entries = [{"question_id": "second"}, {"question_id": "first"}]
    layout = {"questions": [question(), question(number=2), question("second", 3)]}
    attach_shared_scan_layout(entries, layout)
    saved = copy.deepcopy(entries)
    attach_shared_scan_layout(entries, layout)
    self.assertEqual(entries, saved)
    self.assertEqual([p["number"] for p in entries[1]["scan_layout"]["placements"]], [1, 2])
    self.assertEqual(entries[0]["scan_layout"]["placements"][0]["number"], 3)
    self.assertNotIn("seed", entries[0]["scan_layout"])

  def test_rejects_differing_question_or_qr_bounds(self):
    for key in ("regions", "qr_regions"):
      with self.subTest(key=key):
        entries = [{"question_id": "first"}]
        attach_shared_scan_layout(entries, {"questions": [question()]})
        changed = question()
        changed[key][0]["top"] += 0.01
        with self.assertRaisesRegex(ValueError, "bounds differ"):
          attach_shared_scan_layout(entries, {"questions": [changed]})

  def test_rejects_unknown_and_ambiguous_ids(self):
    for entries in ([{"question_id": "other"}],
                    [{"question_id": "first"}, {"question_id": "first"}]):
      with self.assertRaises(ValueError):
        attach_shared_scan_layout(entries, {"questions": [question()]})


class AnswerSlotMarkerTests(unittest.TestCase):
  def test_answer_slot_markers_are_not_stored(self):
    from QuizGenerator.generation.scan_layout import collect_scan_layout
    region = {"kind": "answer", "name": "Q", "question_id": "q", "number": 1, "page": 1,
              "left": 0.1, "top": 0.2, "right": 0.9, "bottom": 0.6}
    marker = {"kind": "answer_slot", "slot": "a0", "number": 1, "page": 1,
              "left": 0.5, "top": 0.4, "right": 0.9, "bottom": 0.5}
    (question,) = collect_scan_layout([{"value": region}, {"value": marker}])["questions"]
    self.assertEqual(len(question["regions"]), 1)
    self.assertNotIn("answer_slots", question)
