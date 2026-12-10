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


def test_audit_inventories_all_bank_references_and_is_read_only(setup_audit):
  course, listing = setup_audit
  listing.return_value = [bank(1, "0.33.0"), bank(2, "0.34.0"), bank(3, "0.35.0")]
  course._requester.request.return_value.json.return_value = {
    "quiz_groups": [group(10, 1), group(11, 2), group(12, None), group(13, 3)]}
  report = audit_question_banks(course)
  assert report["complete"]
  assert report["quizzes_scanned"] == 1
  assert report["groups_seen"] == 4
  assert len(report["references"]) == 3
  row = report["references"][0]
  assert row["bank"]["id"] == 1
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
  assert "local bank-group references" in text and "Ready" in text and "review" in text
  assert row["quiz_url"] in text


def test_no_older_banks_still_scans_quiz_requests(setup_audit):
  course, listing = setup_audit
  listing.return_value = [bank(2, "0.34.0"), bank(3, "0.35.0"), {"id": 4, "title": "Manual bank"}]
  course._requester.request.return_value.json.return_value = {"quiz_groups": [group(10, 2)]}
  report = audit_question_banks(course)
  assert report["complete"] and not report["quiz_scan_skipped"]
  assert len(report["unmanaged_banks"]) == 1
  course.get_quizzes.assert_called_once()
  course._requester.request.assert_called_once()
  assert len(report["banks"]) == 3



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
  assert row["bank"]["configuration"] == "seq_len=2"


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
  assert "All question banks" in text and "Referenced quizzes" in text
  assert "Managed" in text and "Safely delete?" in text
  first_bank = report["banks"][0]
  assert first_bank["use_count"] == 2
  assert first_bank["quiz_count"] == 1
  assert len(first_bank["quizzes"]) == 1
  assert "seq_len=2" in text
  assert "Candidate*" in text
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
  assert "Current bank" in text and "Proposed bank" in text
  assert "(#1)" not in text and "(#2)" not in text
  assert "(#2," not in text
  assert "(1)" in text and "(2)" in text
  assert row["bank"]["configuration"] == configuration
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


def test_bank_pagination_guard_marks_audit_incomplete(setup_audit):
  from QuizGenerator.qti_export import QtiUploadError

  course, listing = setup_audit
  listing.side_effect = QtiUploadError("Canvas question bank pagination repeated banks without progress")
  report = audit_question_banks(course)
  assert not report["complete"]
  assert report["errors"][0]["stage"] == "banks"
  assert "without progress" in report["errors"][0]["message"]
  course.get_quizzes.assert_not_called()


def test_unmanaged_current_and_newer_banks_have_usage_and_deletion_states(setup_audit):
  course, listing = setup_audit
  listing.return_value = [bank(1, "0.34.0"), bank(2, "0.35.0"),
                          {"id": 3, "title": "Instructor's hand-written bank", "assessment_question_count": 7}]
  course._requester.request.return_value.json.return_value = {
    "quiz_groups": [group(10, 1), group(11, 3), group(12, 3)]}
  report = audit_question_banks(course)
  current, newer, manual = report["banks"]
  assert report["schema_version"] == 2
  assert current["replacement_status"] == "current"
  assert current["use_count"] == 1 and current["managed"]
  assert current["can_safely_delete"] is False
  assert newer["replacement_status"] == "newer"
  assert newer["can_roll_forward"] is False
  assert newer["deletion_status"] == "candidate"
  assert newer["can_safely_delete"] is None
  assert not manual["managed"]
  assert manual["use_count"] == 2 and manual["quiz_count"] == 1
  assert manual["quizzes"][0]["quiz_id"] == 7
  assert manual["deletion_status"] == "in_use"
  assert manual["can_safely_delete"] is False
  assert "Instructor's hand-written bank" in format_bank_audit(report, width=120)


def test_unreferenced_old_bank_still_gets_roll_forward_assessment(setup_audit):
  course, listing = setup_audit
  listing.return_value = [bank(1, "0.33.0"), bank(2, "0.34.0")]
  course._requester.request.return_value.json.return_value = {"quiz_groups": []}
  report = audit_question_banks(course)
  old = report["banks"][0]
  assert old["use_count"] == 0 and old["quizzes"] == []
  assert old["can_roll_forward"] is True
  assert old["replacement"]["id"] == 2
  assert old["deletion_status"] == "candidate"
  assert old["can_safely_delete"] is None
  assert "cross-course" in old["deletion_reason"]


def test_failed_usage_scan_blocks_deletion_and_full_roll_forward_claims(setup_audit):
  course, listing = setup_audit
  listing.return_value = [bank(1, "0.33.0"), bank(2, "0.34.0"), {"id": 3, "title": "Manual"}]
  course._requester.request.side_effect = RequestException("forbidden")
  report = audit_question_banks(course)
  assert not report["complete"]
  assert all(bank["deletion_status"] == "unknown" for bank in report["banks"])
  assert all(bank["can_safely_delete"] is None for bank in report["banks"])
  assert report["banks"][0]["can_roll_forward"] is None
  assert not report["banks"][0]["usage_complete"]


def test_unlisted_bank_references_are_visible_without_guessing_metadata(setup_audit):
  course, listing = setup_audit
  listing.return_value = []
  from canvasapi.exceptions import ResourceDoesNotExist
  course._requester.request.side_effect = [
    Mock(json=Mock(return_value={"quiz_groups": [group(10, 1)]})), ResourceDoesNotExist("not found")]
  report = audit_question_banks(course)
  assert report["complete"] and not report["quiz_scan_skipped"]
  assert report["banks"] == []
  assert report["unlisted_references"][0]["bank_id"] == 1
  assert report["unlisted_references"][0]["quiz_id"] == 7
  assert "not_found" in format_bank_audit(report)
  assert "Bank links that could not be verified" in format_bank_audit(report)
  assert not report["bank_links_complete"]
  assert report["broken_references"] == []


def test_roll_forward_capacity_considers_every_use(setup_audit):
  course, listing = setup_audit
  listing.return_value = [bank(1, "0.33.0"), bank(2, "0.34.0", count=100)]
  course._requester.request.return_value.json.return_value = {
    "quiz_groups": [group(10, 1, 1), group(11, 1, 110)]}
  report = audit_question_banks(course)
  old = report["banks"][0]
  assert old["required_count"] == 110
  assert old["replacement_status"] == "undersized"
  assert old["can_roll_forward"] is False
  assert [row["replacement_status"] for row in report["references"]] == ["available", "undersized"]


def test_update_review_only_lists_quizzes_with_older_managed_banks(setup_audit):
  course, listing = setup_audit
  listing.return_value = [bank(1, "0.33.0"), bank(2, "0.34.0"), {"id": 3, "title": "Manual"}]
  course.get_quizzes.return_value = [quiz(7), quiz(8)]
  course._requester.request.side_effect = [
    Mock(json=Mock(return_value={"quiz_groups": [group(10, 1), group(11, 2)]})),
    Mock(json=Mock(return_value={"quiz_groups": [group(12, 2), group(13, 3)]})),
  ]
  text = format_bank_audit(audit_question_banks(course), width=180)
  assert "Bank details" not in text and "Quiz links:" not in text
  review, other = text.split("Other referenced quizzes", 1)
  review = review.split("Quiz update review", 1)[1]
  assert "Review 7" in review and "Review 8" not in review
  assert "Review 8" in other
  assert "Ready for review" in review
  assert "Group 10" in review and "Group 11" not in review
  assert "potential updates, not required content fixes" in review


def test_missing_replacement_has_blocker_next_to_its_quiz(setup_audit):
  course, listing = setup_audit
  listing.return_value = [bank(1, "0.33.0")]
  text = format_bank_audit(audit_question_banks(course), width=180)
  review = text.split("Quiz update review", 1)[1]
  assert "Review 7" in review
  assert "Blocked: target bank missing" in review
  assert "not found" in review
  assert "Ready for review" not in review


@pytest.mark.parametrize("state,count,picks,status,broken", [
  ("active", 10, 5, "healthy", False),
  ("active", 0, 1, "insufficient_questions", True),
  ("active", 3, 5, "insufficient_questions", True),
  ("deleted", 100, 1, "deleted", True),
  ("active", None, 1, "unknown_size", None),
  ("unexpected", 100, 1, "unknown_state", None),
])
def test_individual_bank_lookup_checks_state_and_group_capacity(setup_audit, state, count, picks, status, broken):
  course, listing = setup_audit
  listing.return_value = []
  course._requester.request.side_effect = [
    Mock(json=Mock(return_value={"quiz_groups": [group(10, 42, picks)]})),
    Mock(json=Mock(return_value={"id": 42, "title": "External or deleted bank",
                               "workflow_state": state, "assessment_question_count": count})),
  ]
  report = audit_question_banks(course)
  result, = report["link_checks"]
  assert result["bank_link_status"] == status
  assert result["bank_link_broken"] is broken
  assert len(report["broken_references"]) == (1 if broken is True else 0)
  assert len(report["unverified_references"]) == (1 if broken is None else 0)
  if broken:
    text = format_bank_audit(report, width=160)
    assert "Broken bank links" in text and "Review 7" in text
    assert "External or deleted bank" in text
  if broken is False:
    assert "Unlisted bank links verified healthy" in format_bank_audit(report, width=160)


def test_bank_link_lookup_cache_is_shared_across_quizzes(setup_audit):
  course, listing = setup_audit
  listing.return_value = []
  course.get_quizzes.return_value = [quiz(7), quiz(8)]
  course._requester.request.side_effect = [
    Mock(json=Mock(return_value={"quiz_groups": [group(10, 42, 1)]})),
    Mock(json=Mock(return_value={"quiz_groups": [group(11, 42, 20)]})),
    Mock(json=Mock(return_value={"id": 42, "title": "External", "workflow_state": "active",
                               "assessment_question_count": 10})),
  ]
  report = audit_question_banks(course)
  assert course._requester.request.call_count == 3
  assert [row["bank_link_broken"] for row in report["link_checks"]] == [False, True]
  assert report["broken_references"][0]["quiz_id"] == 8
  assert report["bank_links_complete"]


def test_local_banks_are_checked_without_extra_gets(setup_audit):
  course, listing = setup_audit
  listing.return_value = [bank(1, "0.34.0", count=2)]
  course._requester.request.return_value.json.return_value = {"quiz_groups": [group(10, 1, 3)]}
  report = audit_question_banks(course)
  assert report["broken_references"][0]["bank_link_status"] == "insufficient_questions"
  assert report["banks"][0]["can_safely_delete"] is False
  course._requester.request.assert_called_once()


def test_failed_bank_lookup_is_not_a_confirmed_broken_link(setup_audit):
  course, listing = setup_audit
  listing.return_value = []
  course._requester.request.side_effect = [
    Mock(json=Mock(return_value={"quiz_groups": [group(10, 42)]})), RequestException("timeout")]
  report = audit_question_banks(course)
  assert not report["complete"] and not report["bank_links_complete"]
  assert report["errors"][0]["stage"] == "bank_link"
  assert report["unverified_references"][0]["bank_link_status"] == "lookup_failed"
  assert report["broken_references"] == []


def test_bank_permission_failure_is_unverified_not_deleted(setup_audit):
  from canvasapi.exceptions import Forbidden

  course, listing = setup_audit
  listing.return_value = []
  course._requester.request.side_effect = [
    Mock(json=Mock(return_value={"quiz_groups": [group(10, 42)]})), Forbidden("forbidden")]
  report = audit_question_banks(course)
  assert report["complete"] and not report["bank_links_complete"]
  assert report["unverified_references"][0]["bank_link_status"] == "inaccessible"
  assert report["broken_references"] == []
