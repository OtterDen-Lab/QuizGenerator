"""Run with python -m unittest discover -s tests -p test_page_allocations.py."""
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from QuizGenerator.generation.contentast import Document
from QuizGenerator.generation.quiz import Quiz


def make_quiz(**settings):
  return Quiz.from_exam_dicts([{
    "name": "Allocation test",
    "questions": [{"name": "Example", "points": 2, "class": "FromText",
                   "kwargs": {"text": "Explain your answer.", **settings}}],
  }])[0]


class PageAllocationTests(unittest.TestCase):
  def test_settings_reach_ast(self):
    quiz = make_quiz(questions_per_page=3, extra_pages=1)
    rendered = quiz.get_quiz(rng_seed=42).render("typst")
    self.assertIn("questions_per_page: 3", rendered)
    self.assertIn("extra_pages: 1", rendered)

  def test_invalid_settings(self):
    for settings in ({"questions_per_page": 0}, {"questions_per_page": True},
                     {"questions_per_page": 2.5}, {"extra_pages": -1},
                     {"questions_per_page": 2, "spacing": "SHORT"}):
      with self.subTest(settings=settings), self.assertRaises(ValueError):
        make_quiz(**settings)

  def test_input_order_even_when_optimization_requested(self):
    quiz = make_quiz()
    first = quiz.questions[0]
    second = make_quiz().questions[0]
    second.points_value = 9
    quiz.questions.append(second)
    self.assertEqual(quiz.get_ordered_questions(optimize_layout=True), [first, second])

  @unittest.skipUnless(shutil.which("typst"), "Typst is required")
  def test_typst_boundaries_and_overflow(self):
    # Snap-installed Typst has a private /tmp, so subprocesses cannot see
    # inputs written there by Python. Use the shared checkout instead.
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
      source = Path(directory) / "quiz.typ"
      # Record the actual page and vertical position at each question boundary.
      questions = '\n'.join(
        '#question(1, questions_per_page: 3, question_name: "test")[Hello]'
        for _ in range(6)
      )
      source.write_text(Document.TYPST_HEADER + questions)
      result = subprocess.run(["typst", "query", str(source), "<question-allocation>"],
                              capture_output=True, text=True, check=True)
      positions = [item["value"]["position"] for item in json.loads(result.stdout)]
      self.assertEqual([item["page"] for item in positions], [1, 1, 1, 2, 2, 2])
      self.assertEqual([item["y"] for item in positions[:3]],
                       [item["y"] for item in positions[3:]])
      source.write_text(Document.TYPST_HEADER +
                        '#question(1, questions_per_page: 2)[Half]'
                        '#question(1, questions_per_page: 1, extra_pages: 2)[Full]'
                        '#question(1, questions_per_page: 2)[Next]')
      result = subprocess.run(["typst", "query", str(source), "<question-allocation>"],
                              capture_output=True, text=True, check=True)
      positions = [item["value"]["position"] for item in json.loads(result.stdout)]
      self.assertEqual([item["page"] for item in positions], [1, 2, 5])
      # Wrapped prose must be measured at printable width, not intrinsic width.
      prose = "Explain how this operation changes the filesystem state. " * 8
      source.write_text(Document.TYPST_HEADER +
                        '#question(1, questions_per_page: 3)[' + prose + ']')
      subprocess.run(["typst", "query", str(source), "<question-allocation>"],
                     capture_output=True, text=True, check=True)
      source.write_text(Document.TYPST_HEADER +
                        '#question(1, questions_per_page: 100, question_name: "Too tall")[Hello]')
      result = subprocess.run(["typst", "query", str(source), "<question-allocation>"],
                              capture_output=True, text=True)
      self.assertNotEqual(result.returncode, 0)
      self.assertIn("Too tall", result.stderr)
      self.assertIn("allocation provides", result.stderr)

  @unittest.skipUnless(shutil.which("typst"), "Typst is required")
  def test_first_page_header_leaves_room_for_two_half_page_questions(self):
    from QuizGenerator.generation import contentast as ca
    document = Document(title="Header test")
    for number in range(4):
      document.add_element(ca.Question(
        body=ca.Section([ca.Paragraph(["Short response"])]),
        explanation=ca.Section(), questions_per_page=2,
        name=str(number), show_pdf_aids=False,
      ))
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
      source = Path(directory) / "quiz.typ"
      source.write_text(document.render("typst"))
      result = subprocess.run(
        ["typst", "eval", "query(<question-allocation>)", "--in", str(source)],
        capture_output=True, text=True, check=True,
      )
      allocations = [item["value"] for item in json.loads(result.stdout)]
      self.assertEqual([item["position"]["page"] for item in allocations], [1, 1, 2, 2])
      self.assertEqual([item["number"] for item in allocations], [1, 2, 3, 4])

  @unittest.skipUnless(shutil.which("typst"), "Typst is required")
  def test_full_page_questions_start_below_heading_on_page_one(self):
    from QuizGenerator.generation import contentast as ca
    for title in ("Exam", "Attention, Transformers, and Reinforcement Learning " * 3):
      with self.subTest(title=title):
        document = Document(title=title)
        for number in range(3):
          document.add_element(ca.Question(
            body=ca.Section([ca.Paragraph(["Show your work."])]),
            explanation=ca.Section(), questions_per_page=1,
            name=str(number), show_pdf_aids=False,
          ))
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
          source = Path(directory) / "quiz.typ"
          source.write_text(document.render("typst"))
          result = subprocess.run(
            ["typst", "eval", "query(<question-allocation>)", "--in", str(source)],
            capture_output=True, text=True, check=True,
          )
          allocations = [item["value"] for item in json.loads(result.stdout)]
          self.assertEqual([item["position"]["page"] for item in allocations], [1, 2, 3])
          self.assertEqual([item["number"] for item in allocations], [1, 2, 3])

  @unittest.skipUnless(shutil.which("typst"), "Typst is required")
  def test_scan_layout_for_legacy_and_allocated_questions(self):
    from QuizGenerator.generation.scan_layout import collect_scan_layout
    source_text = Document.TYPST_HEADER + (
      '#question(1, question_name: "Legacy", question_id: "legacy")[Hello]'
      '#question(1, questions_per_page: 2, question_name: "Allocated", '
      'question_id: "allocated")[Hello]'
    )
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
      source = Path(directory) / "scan.typ"
      source.write_text(source_text)
      result = subprocess.run(
        ["typst", "eval", "query(<scan-layout>)", "--in", str(source)],
        capture_output=True, text=True, check=True,
      )
    legacy, allocated = collect_scan_layout(json.loads(result.stdout))["questions"]
    self.assertEqual(legacy["question_id"], "legacy")
    self.assertEqual(legacy["number"], 1)
    self.assertEqual(legacy["boundary_status"], "unsupported_legacy_spacing")
    self.assertEqual(legacy["regions"], [])
    self.assertEqual(allocated["question_id"], "allocated")
    self.assertEqual(allocated["number"], 2)
    self.assertEqual(allocated["boundary_status"], "allocated")
    self.assertEqual(len(allocated["regions"]), 1)

  @unittest.skipUnless(shutil.which("typst"), "Typst is required")
  def test_scan_regions_include_writing_space_qr_and_extra_pages(self):
    from QuizGenerator.generation.scan_layout import collect_scan_layout
    svg = "<svg xmlns='http://www.w3.org/2000/svg' width='20' height='20'><rect width='20' height='20'/></svg>"
    source_text = Document.TYPST_HEADER + (
      '#question(1, questions_per_page: 2, extra_pages: 2, '
      f'qr_code: bytes("{svg}"), question_name: "First")[Hello]'
      '#question(1, questions_per_page: 2, question_name: "Next")[Hello]'
    )
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
      source = Path(directory) / "scan.typ"
      source.write_text(source_text)
      result = subprocess.run(
        ["typst", "eval", "query(<scan-layout>)", "--in", str(source)],
        capture_output=True, text=True, check=True,
      )
    first, second = collect_scan_layout(json.loads(result.stdout))["questions"]
    self.assertEqual([r["page"] for r in first["regions"]], [1, 2, 3])
    self.assertEqual(second["regions"][0]["page"], 4)
    self.assertAlmostEqual(first["regions"][0]["bottom"], 0.5)
    self.assertEqual(len(first["qr_regions"]), 1)
    qr = first["qr_regions"][0]
    answer = first["regions"][0]
    self.assertGreater(qr["left"], answer["left"])
    self.assertLess(qr["bottom"], answer["bottom"])
    self.assertAlmostEqual(qr["right"] - qr["left"], 2 / 21.59)
    for question in (first, second):
      for region in question["regions"] + question["qr_regions"]:
        self.assertLess(region["left"], region["right"])
        self.assertLess(region["top"], region["bottom"])
