import copy
import json
import re
from types import SimpleNamespace

import pytest
from requests import RequestException

from QuizGenerator.bank_roll_forward import apply_roll_forward, prepare_roll_forward


class FakeCourse:
  """Stateful Canvas fixture: groups, mixed root order, and partial failures."""
  id = 3

  def __init__(self):
    self._requester = self
    self.published = False
    self.submissions = []
    self.calls = []
    self.failure = None
    self.next_id = 100
    self.groups = {
      10: dict(id=10, name="Practice", pick_count=2, question_points=2,
               assessment_question_bank_id=1, position=2),
      20: dict(id=20, name="Inline group", pick_count=1, question_points=1,
               assessment_question_bank_id=None, position=3),
    }
    self.questions = [dict(id=101, position=1, quiz_group_id=None),
                      dict(id=102, position=4, quiz_group_id=None),
                      dict(id=103, position=1, quiz_group_id=20)]
    self.order = [{"id": 101, "type": "question"}, {"id": 10, "type": "group"},
                  {"id": 20, "type": "group"}, {"id": 102, "type": "question"}]
    self.bank = dict(id=2, title="0.34.3 : schedulingquestion", workflow_state="active",
                     context_id=3, context_type="Course", assessment_question_count=100)

  def normalize(self):
    for position, item in enumerate(self.order, 1):
      if item["type"] == "group":
        self.groups[item["id"]]["position"] = position
      else:
        next(q for q in self.questions if q["id"] == item["id"])["position"] = position

  def get_quiz(self, quiz_id):
    return SimpleNamespace(published=self.published, title="Practice", description="Keep me",
      quiz_type="practice_quiz", allowed_attempts=-1, assignment_group_id=6,
      points_possible=2 + sum(g["pick_count"] * g["question_points"] for g in self.groups.values()),
      question_count=2 + sum(g["pick_count"] for g in self.groups.values()),
      get_submissions=lambda: iter(self.submissions),
      get_questions=lambda: iter(SimpleNamespace(**q) for q in copy.deepcopy(self.questions)))

  def request(self, method, endpoint, _kwargs=None):
    self.calls.append((method, endpoint))
    def response(data=None, status=200):
      return SimpleNamespace(json=lambda: copy.deepcopy(data), status_code=status)
    if method == "GET" and endpoint == "question_banks/2":
      return response(self.bank)
    if method == "GET" and endpoint.endswith("/groups"):
      return response({"quiz_groups": list(self.groups.values())})
    if method == "POST" and endpoint.endswith("/groups"):
      payload = {re.search(r'\[([^\[\]]+)\]$', key).group(1): value for key, value in _kwargs}
      if self.failure == "wrong_bank":
        payload["assessment_question_bank_id"] = 99
      new = {**payload, "id": self.next_id, "position": len(self.order) + 1}
      self.next_id += 1
      self.groups[new["id"]] = new
      self.order.append({"id": new["id"], "type": "group"})
      if self.failure == "create_timeout":
        raise RequestException("Create response lost")
      return response({"quiz_groups": [new]}, 201)
    if method == "POST" and endpoint.endswith("/reorder"):
      if self.failure != "ignore_reorder":
        self.order = [{re.search(r"\[([^\[\]]+)\]$", key).group(1): value
                       for key, value in _kwargs[i:i+2]} for i in range(0, len(_kwargs), 2)]
        self.normalize()
      return response(status=204)
    if method == "DELETE":
      group_id = int(endpoint.rsplit("/", 1)[1])
      if self.failure == "delete_fails" and group_id == 10:
        raise RequestException("Delete failed")
      del self.groups[group_id]
      self.order = [item for item in self.order if not (item["type"] == "group" and item["id"] == group_id)]
      self.normalize()
      if self.failure == "delete_timeout" and group_id == 10:
        raise RequestException("Delete response lost")
      return response(status=204)
    raise AssertionError((method, endpoint))


def audit_for(course):
  return {"complete": True, "target_version": "0.34.3", "references": [{
    "quiz_id": 7, "quiz_title": "Practice", "quiz_url": "https://canvas.example/quizzes/7",
    "group_id": 10, "group_name": "Practice", "position": 2,
    "bank_id": 1, "bank": {"id": 1, "title": "0.33.0 : schedulingquestion"},
    "published": False, "pick_count": 2, "question_points": 2,
    "required_count": 100, "replacement_status": "available", "bank_link_status": "healthy",
    "replacement": {"id": 2, "title": course.bank["title"]},
  }]}


def test_replacement_preserves_mixed_order_settings_and_inline_group(tmp_path):
  course = FakeCourse()
  before = course.get_quiz(7)
  plan = prepare_roll_forward(course, audit_for(course))
  assert len(plan["eligible"]) == 1
  assert all(method == "GET" for method, _ in course.calls)
  journal = tmp_path / "journal.json"
  result = apply_roll_forward(course, plan, journal)
  assert result["status"] == "complete"
  assert result["quizzes"][0]["status"] == "updated"
  assert 10 not in course.groups
  assert course.groups[100]["assessment_question_bank_id"] == 2
  assert (course.groups[100]["name"], course.groups[100]["pick_count"], course.groups[100]["question_points"]) == ("Practice", 2, 2)
  assert course.order == [{"id": 101, "type": "question"}, {"id": 100, "type": "group"},
                         {"id": 20, "type": "group"}, {"id": 102, "type": "question"}]
  assert course.questions[-1]["quiz_group_id"] == 20
  assert course.get_quiz(7).points_possible == before.points_possible
  assert course.get_quiz(7).question_count == before.question_count
  assert not course.published
  assert json.loads(journal.read_text())["quizzes"][0]["created"] == {"10": 100}
  deletes = [i for i, call in enumerate(course.calls) if call[0] == "DELETE"]
  reorders = [i for i, call in enumerate(course.calls) if call[0] == "POST" and call[1].endswith("reorder")]
  assert reorders[0] < deletes[0]


@pytest.mark.parametrize("problem", ["published", "attempts", "embedded", "stale", "capacity", "incomplete"])
def test_planning_skips_unsafe_cases_without_writing(problem):
  course = FakeCourse()
  audit = audit_for(course)
  if problem == "published":
    course.published = True
  elif problem == "attempts":
    course.submissions = [SimpleNamespace(workflow_state="complete")]
  elif problem == "embedded":
    course.questions.append(dict(id=999, position=1, quiz_group_id=10))
  elif problem == "stale":
    course.groups[10]["pick_count"] = 3
  elif problem == "capacity":
    course.bank["assessment_question_count"] = 5
  else:
    audit["complete"] = False
  plan = prepare_roll_forward(course, audit)
  assert plan["eligible"] == []
  assert plan["skipped"] or plan["blocked_reason"]
  assert all(method == "GET" for method, _ in course.calls)


def test_quiz_filter_and_preview_attempts():
  course = FakeCourse()
  course.submissions = [SimpleNamespace(workflow_state="preview")]
  assert prepare_roll_forward(course, audit_for(course), quiz_ids=[8])["eligible"] == []
  assert len(prepare_roll_forward(course, audit_for(course), quiz_ids=[7])["eligible"]) == 1


@pytest.mark.parametrize("failure", ["wrong_bank", "ignore_reorder"])
def test_failed_staging_restores_originals_before_any_original_delete(tmp_path, failure):
  course = FakeCourse()
  plan = prepare_roll_forward(course, audit_for(course))
  course.failure = failure
  result = apply_roll_forward(course, plan, tmp_path / "journal.json")
  assert result["status"] == "stopped"
  assert result["quizzes"][0]["status"] == "originals_preserved"
  assert set(course.groups) == {10, 20}
  assert not any(method == "DELETE" and endpoint.endswith("/10") for method, endpoint in course.calls)


@pytest.mark.parametrize("failure", ["delete_fails", "delete_timeout", "create_timeout"])
def test_ambiguous_or_partial_failure_keeps_verified_replacements_and_stops(tmp_path, failure):
  course = FakeCourse()
  plan = prepare_roll_forward(course, audit_for(course))
  course.failure = failure
  path = tmp_path / "journal.json"
  result = apply_roll_forward(course, plan, path)
  assert result["status"] == "stopped"
  assert result["quizzes"][0]["status"] == "manual_review_required"
  assert 100 in course.groups
  assert not any(method == "DELETE" and endpoint.endswith("/100") for method, endpoint in course.calls)
  assert json.loads(path.read_text())["quizzes"][0]["phase"] in ("create_requested", "delete_requested")


@pytest.mark.parametrize("change", ["publish", "capacity", "rename"])
def test_revalidates_after_approval_before_mutation(tmp_path, change):
  course = FakeCourse()
  plan = prepare_roll_forward(course, audit_for(course))
  if change == "publish":
    course.published = True
  elif change == "capacity":
    course.bank["assessment_question_count"] = 1
  else:
    course.groups[10]["name"] = "Someone edited me"
  result = apply_roll_forward(course, plan, tmp_path / "journal.json")
  assert result["status"] == "stopped"
  assert all(method == "GET" for method, _ in course.calls)


def test_multiple_groups_are_replaced_as_one_quiz_operation(tmp_path):
  course = FakeCourse()
  course.groups[11] = {**course.groups[10], "id": 11, "name": "Second group", "position": 5}
  course.order.append({"id": 11, "type": "group"})
  audit = audit_for(course)
  audit["references"].append({**audit["references"][0], "group_id": 11, "group_name": "Second group", "position": 5})
  plan = prepare_roll_forward(course, audit)
  result = apply_roll_forward(course, plan, tmp_path / "journal.json")
  assert result["status"] == "complete"
  assert result["quizzes"][0]["created"] == {"10": 100, "11": 101}
  assert [item["id"] for item in course.order] == [101, 100, 20, 102, 101]
  # Question IDs and group IDs have separate namespaces; both 101 entries remain.
  assert [item["type"] for item in course.order] == ["question", "group", "group", "question", "group"]


def test_stops_batch_after_first_quiz_failure(tmp_path):
  course = FakeCourse()
  plan = prepare_roll_forward(course, audit_for(course))
  plan["eligible"].append({**plan["eligible"][0], "quiz_id": 8})
  plan["snapshots"]["8"] = copy.deepcopy(plan["snapshots"]["7"])
  course.failure = "delete_fails"
  course.calls.clear()
  result = apply_roll_forward(course, plan, tmp_path / "journal.json")
  assert [quiz["quiz_id"] for quiz in result["quizzes"]] == [7]
  assert not any("/quizzes/8/" in endpoint for _, endpoint in course.calls)


def test_unwritable_journal_fails_before_canvas_writes(tmp_path):
  course = FakeCourse()
  plan = prepare_roll_forward(course, audit_for(course))
  blocked = tmp_path / "not-a-directory"
  blocked.write_text("file")
  with pytest.raises(OSError):
    apply_roll_forward(course, plan, blocked / "journal.json")
  assert all(method == "GET" for method, _ in course.calls)


def test_unfinished_recovery_journal_is_not_overwritten(tmp_path):
  from QuizGenerator.bank_roll_forward import RollForwardError

  course = FakeCourse()
  plan = prepare_roll_forward(course, audit_for(course))
  path = tmp_path / "journal.json"
  previous = '{"status":"stopped","important":"recovery state"}'
  path.write_text(previous)
  with pytest.raises(RollForwardError, match="unfinished recovery journal"):
    apply_roll_forward(course, plan, path)
  assert path.read_text() == previous
  assert all(method == "GET" for method, _ in course.calls)
