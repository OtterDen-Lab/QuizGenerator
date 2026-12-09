from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from requests import RequestException

from QuizGenerator.bank_audit import audit_question_banks, format_bank_audit


def bank(bank_id, code_version, *, config="", count=100, name="cst463.attention.self-attention"):
  return {"id": bank_id, "title": f"{code_version} : {name}" + (f" : {config}" if config else ""),
          "assessment_question_count": count, "workflow_state": "active"}


def quiz(quiz_id):
  return SimpleNamespace(id=quiz_id, title=f"Review {quiz_id}",
                         html_url=f"https://canvas.example/courses/3/quizzes/{quiz_id}", published=False)


def group(group_id, bank_id, picks=1):
  return {"id": group_id, "name": f"Group {group_id}", "assessment_question_bank_id": bank_id,
          "pick_count": picks, "question_points": 2.5, "position": group_id}


@pytest.fixture
def setup_audit(monkeypatch):
  monkeypatch.setattr("QuizGenerator.bank_audit.version", lambda _: "0.34.0")
  course = Mock(id=3)
  listing = Mock(return_value=[])
  monkeypatch.setattr("QuizGenerator.bank_audit.QuestionBanks._list", listing)
  course.get_quizzes.return_value = [quiz(7)]
  course._requester.request.return_value.json.return_value = {"quiz_groups": [group(10, 1)]}
  return course, listing


def test_audit_links_only_older_bank_references_and_is_read_only(setup_audit):
  course, listing = setup_audit
  listing.return_value = [bank(1, "0.33.0"), bank(2, "0.34.0"), bank(3, "0.35.0")]
  course._requester.request.return_value.json.return_value = {
    "quiz_groups": [group(10, 1), group(11, 2), group(12, None), group(13, 3)]}
  report = audit_question_banks(course)
  assert report["complete"]
  assert report["quizzes_scanned"] == 1
  assert report["groups_seen"] == 4
  row, = report["references"]
  assert row["old_bank"]["id"] == 1
  assert row["replacement"]["id"] == 2
  assert row["replacement_status"] == "available"
  assert (row["pick_count"], row["question_points"], row["position"]) == (1, 2.5, 10)
  assert row["quiz_id"] == 7
  listing.assert_called_once()
  course.get_quizzes.assert_called_once()
  course._requester.request.assert_called_once_with("GET", "courses/3/quizzes/7/groups")
  course.create_quiz.assert_not_called()
  course.create_content_migration.assert_not_called()
  text = format_bank_audit(report)
  assert "older-bank references" in text and "available" in text
  assert row["quiz_url"] in text


def test_no_older_banks_skips_quiz_requests(setup_audit):
  course, listing = setup_audit
  listing.return_value = [bank(2, "0.34.0"), bank(3, "0.35.0"), {"id": 4, "title": "Manual bank"}]
  report = audit_question_banks(course)
  assert report["complete"] and report["quiz_scan_skipped"]
  assert len(report["unmanaged_banks"]) == 1
  course.get_quizzes.assert_not_called()
  course._requester.request.assert_not_called()


@pytest.mark.parametrize("candidates,picks,status", [
  ([], 1, "missing"),
  ([bank(2, "0.34.0", count=50)], 1, "undersized"),
  ([bank(2, "0.34.0", count=100)], 101, "undersized"),
  ([bank(2, "0.34.0", count=None)], 1, "unknown_size"),
  ([bank(2, "0.34.0"), bank(3, "0.34.0")], 1, "ambiguous"),
])
def test_replacement_problems_are_explicit(setup_audit, candidates, picks, status):
  course, listing = setup_audit
  listing.return_value = [bank(1, "0.33.0"), *candidates]
  course._requester.request.return_value.json.return_value = {"quiz_groups": [group(10, 1, picks)]}
  row, = audit_question_banks(course)["references"]
  assert row["replacement_status"] == status
  assert row["required_count"] == max(100, picks)


def test_configuration_and_class_must_match_exactly(setup_audit):
  course, listing = setup_audit
  listing.return_value = [bank(1, "0.33.0", config="seq_len=2"),
                          bank(2, "0.34.0", config="seq_len=3"), bank(3, "0.34.0"),
                          bank(4, "0.34.0", config="seq_len=2", name="different.class")]
  row, = audit_question_banks(course)["references"]
  assert row["replacement_status"] == "missing"
  listing.return_value.append(bank(5, "0.34.0", config="seq_len=2"))
  row, = audit_question_banks(course)["references"]
  assert row["replacement"]["id"] == 5
  assert row["old_bank"]["configuration"] == "seq_len=2"


def test_versions_compare_numerically_and_handle_prereleases(setup_audit, monkeypatch):
  course, listing = setup_audit
  monkeypatch.setattr("QuizGenerator.bank_audit.version", lambda _: "0.10.0")
  listing.return_value = [bank(1, "0.9.0"), bank(2, "0.10.0rc1"), bank(3, "0.10.0"),
                          bank(4, "invalid")]
  report = audit_question_banks(course)
  assert [b["id"] for b in report["older_banks"]] == [1, 2]
  assert [b["id"] for b in report["unmanaged_banks"]] == [4]


def test_group_failure_keeps_scanning_other_quizzes(setup_audit):
  course, listing = setup_audit
  listing.return_value = [bank(1, "0.33.0")]
  course.get_quizzes.return_value = [quiz(7), quiz(8)]
  course._requester.request.side_effect = [RequestException("forbidden"),
    Mock(json=Mock(return_value={"quiz_groups": [group(10, 1)]}))]
  report = audit_question_banks(course)
  assert not report["complete"]
  assert (report["quizzes_seen"], report["quizzes_scanned"]) == (2, 1)
  assert report["errors"][0]["quiz_id"] == 7
  assert report["references"][0]["quiz_id"] == 8
  assert "INCOMPLETE" in format_bank_audit(report)


def test_later_quiz_page_failure_preserves_results(setup_audit):
  course, listing = setup_audit
  listing.return_value = [bank(1, "0.33.0")]
  def pages():
    yield quiz(7)
    raise RequestException("page failed")
  course.get_quizzes.return_value = pages()
  report = audit_question_banks(course)
  assert not report["complete"] and len(report["references"]) == 1
  assert report["errors"][0]["stage"] == "quizzes"


def test_bank_listing_failure_does_not_claim_clean_scan(setup_audit):
  course, listing = setup_audit
  listing.side_effect = RequestException("bank listing failed")
  report = audit_question_banks(course)
  assert not report["complete"]
  assert not report["quiz_scan_skipped"]
  assert report["errors"][0]["stage"] == "banks"
  course.get_quizzes.assert_not_called()


def test_audit_tables_count_distinct_quizzes_and_preserve_details(setup_audit):
  from copy import deepcopy

  course, listing = setup_audit
  listing.return_value = [bank(1, "0.33.0"), bank(2, "0.34.0"), bank(3, "0.32.0", config="seq_len=2")]
  course._requester.request.return_value.json.return_value = {
    "quiz_groups": [group(10, 1), group(11, 1)]}
  report = audit_question_banks(course)
  original = deepcopy(report)
  text = format_bank_audit(report, width=180)
  assert "Older banks" in text and "Quiz usage" in text
  assert "Class / configuration" in text and "Quizzes" in text
  summary = text.split("Quiz usage")[0]
  first_bank = next(line for line in summary.splitlines() if line.strip().startswith("1 "))
  # Two groups in one quiz must not inflate the bank's distinct quiz count.
  assert first_bank.split()[-2:] == ["1", "available"]
  assert "seq_len=2" in summary
  assert "Not assessed" in summary
  assert "Group 10" in text and "Group 11" in text
  assert text.count(report["references"][0]["quiz_url"]) == 1
  assert report == original


def test_narrow_audit_keeps_literal_configuration_and_full_links(setup_audit):
  course, listing = setup_audit
  configuration = 'label="[red]literal[/red]",seq_len=2'
  listing.return_value = [bank(1, "0.33.0", config=configuration), bank(2, "0.34.0", config=configuration)]
  report = audit_question_banks(course)
  row = report["references"][0]
  row["quiz_title"] = "Review [bold]literal[/bold]"
  row["quiz_url"] += "?long_parameter=" + "x" * 100
  text = format_bank_audit(report, width=65)
  assert row["old_bank"]["title"] in text
  assert row["expected_title"] in text
  assert row["quiz_url"] in text
  assert "\x1b[" not in text


def test_incomplete_tables_do_not_claim_banks_are_unused(setup_audit):
  course, listing = setup_audit
  listing.return_value = [bank(1, "0.33.0")]
  course._requester.request.side_effect = RequestException("permission denied")
  text = format_bank_audit(audit_question_banks(course), width=100)
  assert "INCOMPLETE" in text
  assert "observed references only" in text
  assert "ERROR" in text and "permission denied" in text
  assert "unused" not in text.lower()
