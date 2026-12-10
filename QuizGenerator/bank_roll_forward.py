"""Reviewed, journaled bank-group replacement for unpublished Classic Quizzes."""
from __future__ import annotations

import copy
import json
from collections import defaultdict
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

from canvasapi.util import combine_kwargs
from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

_GROUP_FIELDS = ("id", "name", "pick_count", "question_points", "assessment_question_bank_id", "position")
_SETTINGS = ("title", "description", "quiz_type", "allowed_attempts", "assignment_group_id",
             "points_possible", "question_count")
_OLDER = {"available", "missing", "ambiguous", "undersized", "unknown_size"}


class RollForwardError(RuntimeError):
  pass


def check_journal_path(path):
  """Retain an unfinished operation's recovery information across retries."""
  path = Path(path)
  if path.is_file():
    try:
      previous = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError):
      return
    if isinstance(previous, dict) and previous.get("status") in ("applying", "stopped"):
      raise RollForwardError("An unfinished recovery journal already exists at " + str(path)
                             + "; review it and choose a new output path before retrying")


def _unpublished_quiz(course, quiz_id):
  quiz = course.get_quiz(quiz_id)
  if getattr(quiz, "published", None) is not False:
    raise RollForwardError("Quiz is published or its publication state is unknown")
  if any(getattr(submission, "workflow_state", None) != "preview" for submission in quiz.get_submissions()):
    raise RollForwardError("Quiz has student submissions or attempts")
  return quiz


def _state(course, quiz_id):
  quiz = _unpublished_quiz(course, quiz_id)
  data = course._requester.request("GET", f"courses/{course.id}/quizzes/{quiz_id}/groups").json()
  groups = [{key: group[key] for key in _GROUP_FIELDS} for group in data["quiz_groups"]]
  questions = [{"id": question.id, "position": question.position,
                "quiz_group_id": getattr(question, "quiz_group_id", None)} for question in quiz.get_questions()]
  roots = [{"id": g["id"], "type": "group", "position": g["position"]} for g in groups]
  roots.extend({"id": q["id"], "type": "question", "position": q["position"]}
               for q in questions if q["quiz_group_id"] is None)
  positions = [root["position"] for root in roots]
  if any(type(position) is not int or position < 1 for position in positions) or len(set(positions)) != len(positions):
    raise RollForwardError("Quiz root order is missing or ambiguous")
  order = [{"id": root["id"], "type": root["type"]} for root in sorted(roots, key=lambda root: root["position"])]
  return {"groups": sorted(groups, key=lambda group: group["id"]),
          "questions": sorted(questions, key=lambda question: question["id"]), "order": order,
          "settings": {key: getattr(quiz, key) for key in _SETTINGS if hasattr(quiz, key)}}


def _validate_target(course, row):
  target = row["replacement"]
  bank = course._requester.request("GET", f"question_banks/{target['id']}",
                                  _kwargs=combine_kwargs(include_question_count=True)).json()
  if (bank.get("id") != target["id"] or bank.get("title") != target["title"]
      or bank.get("workflow_state") != "active" or bank.get("context_type") != "Course"
      or bank.get("context_id") != course.id):
    raise RollForwardError(f"Replacement bank {target['id']} changed or is not an active bank in this course")
  count = bank.get("assessment_question_count")
  if type(count) is not int or count < row["required_count"]:
    raise RollForwardError(f"Replacement bank {target['id']} has insufficient or unknown capacity")


def _matches(group, expected):
  return all(group[key] == expected[key] for key in _GROUP_FIELDS if key not in ("id", "position"))


def prepare_roll_forward(course, audit, *, quiz_ids=None):
  """Build a concrete plan and read all affected quiz structures before approval."""
  plan = {"schema_version": 1, "course_id": course.id, "target_version": audit["target_version"],
          "created_at": datetime.now(timezone.utc).isoformat(), "eligible": [], "skipped": [],
          "snapshots": {}, "blocked_reason": None}
  if not audit["complete"]:
    plan["blocked_reason"] = "Audit is incomplete; no updates can be approved"
    return plan
  selected = set(quiz_ids or [])
  by_quiz = defaultdict(list)
  for reference in audit["references"]:
    if reference["replacement_status"] not in _OLDER or (selected and reference["quiz_id"] not in selected):
      continue
    row = copy.deepcopy(reference)
    reason = None
    if row["published"] is not False:
      reason = "Published quiz or unknown publication state"
    elif row["replacement_status"] != "available":
      reason = "Replacement " + row["replacement_status"]
    elif row.get("bank_link_status") not in ("healthy", "insufficient_questions"):
      reason = "Source bank link is not verified"
    if reason:
      plan["skipped"].append({**row, "reason": reason})
    else:
      by_quiz[row["quiz_id"]].append(row)
  for quiz_id, rows in sorted(by_quiz.items()):
    try:
      state = _state(course, quiz_id)
      groups = {group["id"]: group for group in state["groups"]}
      validated_targets = set()
      for row in rows:
        original = groups.get(row["group_id"])
        if original is None or any(original[key] != row[audit_key] for key, audit_key in (
          ("name", "group_name"), ("pick_count", "pick_count"), ("question_points", "question_points"),
          ("position", "position"), ("assessment_question_bank_id", "bank_id"),
        )):
          raise RollForwardError("Quiz group changed since the audit")
        if any(question["quiz_group_id"] == original["id"] for question in state["questions"]):
          raise RollForwardError("Source bank group contains embedded questions")
        if row["replacement"]["id"] not in validated_targets:
          # Validate each group's capacity even if the same bank is used twice.
          required = max(r["required_count"] for r in rows if r["replacement"]["id"] == row["replacement"]["id"])
          _validate_target(course, {**row, "required_count": required})
          validated_targets.add(row["replacement"]["id"])
      plan["snapshots"][str(quiz_id)] = state
      plan["eligible"].extend(rows)
    except Exception as exc:
      plan["skipped"].extend({**row, "reason": str(exc)} for row in rows)
  return plan


def format_roll_forward_plan(plan, *, width=None):
  output = StringIO()
  console = Console(file=output, width=width or Console().width, color_system=None)
  console.print(Text(f"Roll-forward plan: course {plan['course_id']}, target {plan['target_version']}"))
  console.print(f"{len(plan['eligible'])} groups across {len(plan['snapshots'])} unpublished quizzes eligible; {len(plan['skipped'])} groups skipped.")
  table = Table(box=box.SIMPLE, show_lines=True)
  for label in ("Quiz / group", "Current bank", "Replacement bank", "Selection", "Action"):
    table.add_column(label, overflow="fold")
  for row in plan["eligible"] + plan["skipped"]:
    replacement = row.get("replacement")
    table.add_row(Text(f"{row['quiz_title']} ({row['quiz_id']})\n{row['group_name']} ({row['group_id']})"),
                  Text(f"{row['bank']['title']} ({row['bank_id']})"),
                  Text(f"{replacement['title']} ({replacement['id']})" if replacement else row["replacement_status"]),
                  Text(f"Pick {row['pick_count']}; {row['question_points']} points each"),
                  Text("Skip: " + row["reason"] if "reason" in row else "Replace group"))
  console.print(table)
  if plan["blocked_reason"]:
    console.print(Text(plan["blocked_reason"]))
  console.print("Replacement groups receive new IDs. Quizzes stay unpublished. No banks are created or deleted.")
  return output.getvalue().rstrip()


def _reorder(course, quiz_id, order):
  response = course._requester.request("POST", f"courses/{course.id}/quizzes/{quiz_id}/reorder",
                                       _kwargs=combine_kwargs(order=order))
  if response.status_code != 204:
    raise RollForwardError("Canvas did not confirm quiz reordering")


def _delete_group(course, quiz_id, group_id):
  response = course._requester.request("DELETE", f"courses/{course.id}/quizzes/{quiz_id}/groups/{group_id}")
  if response.status_code != 204:
    raise RollForwardError(f"Canvas did not confirm deletion of group {group_id}")


def _verify_staged(state, original, created, order):
  expected_ids = {g["id"] for g in original["groups"]} | set(created.values())
  if {g["id"] for g in state["groups"]} != expected_ids or state["order"] != order:
    raise RollForwardError("Staged quiz structure does not match the reviewed plan")
  groups = {g["id"]: g for g in state["groups"]}
  if any(not _matches(groups[g["id"]], g) for g in original["groups"]):
    raise RollForwardError("An original group changed while staging replacements")
  for key, value in original["settings"].items():
    if key not in ("points_possible", "question_count") and state["settings"].get(key) != value:
      raise RollForwardError("Quiz settings changed while staging replacements")
  if state["questions"] != original["questions"]:
    # Reordering may change root positions, but never question membership/IDs.
    before = [{k: v for k, v in q.items() if k != "position"} for q in original["questions"]]
    after = [{k: v for k, v in q.items() if k != "position"} for q in state["questions"]]
    if before != after:
      raise RollForwardError("Quiz questions changed while staging replacements")


def apply_roll_forward(course, plan, journal_path):
  """Apply an already approved plan; stop on the first failure and journal it."""
  if plan["blocked_reason"] or plan["course_id"] != course.id:
    raise RollForwardError("Plan is blocked or belongs to another course")
  journal = {"plan": plan, "status": "applying", "quizzes": []}
  path = Path(journal_path)
  check_journal_path(path)
  path.parent.mkdir(parents=True, exist_ok=True)

  def save():
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(journal, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)

  save()  # Fail before any Canvas write if the journal cannot be written.
  by_quiz = defaultdict(list)
  for row in plan["eligible"]:
    by_quiz[row["quiz_id"]].append(row)
  for quiz_id, rows in sorted(by_quiz.items()):
    original = plan["snapshots"][str(quiz_id)]
    result = {"quiz_id": quiz_id, "status": "validating", "created": {}, "deleted_originals": [],
              "phase": "before_writes", "error": None}
    journal["quizzes"].append(result)
    created, expected_new = {}, {}
    deletion_attempted = False
    ambiguous_create = False
    try:
      if _state(course, quiz_id) != original:
        raise RollForwardError("Quiz changed since the plan was reviewed")
      for row in rows:
        _validate_target(course, row)
      for row in rows:
        _unpublished_quiz(course, quiz_id)
        payload = {"name": row["group_name"], "pick_count": row["pick_count"],
                   "question_points": row["question_points"], "assessment_question_bank_id": row["replacement"]["id"]}
        result.update(phase="create_requested", pending_original_group=row["group_id"])
        save()
        ambiguous_create = True
        response = course._requester.request("POST", f"courses/{course.id}/quizzes/{quiz_id}/groups",
                                             _kwargs=combine_kwargs(quiz_groups=[payload]))
        new_group = response.json()["quiz_groups"][0]
        new_id = new_group["id"]
        if type(new_id) is not int or new_id in {g["id"] for g in original["groups"]} | set(created.values()):
          raise RollForwardError("Canvas returned an invalid replacement group ID")
        created[row["group_id"]] = new_id
        expected_new[new_id] = payload
        result["created"][str(row["group_id"])] = new_id
        ambiguous_create = False
        result["phase"] = "created"
        save()
        if any(new_group.get(key) != value for key, value in payload.items()):
          raise RollForwardError("Canvas returned replacement group settings that differ from the plan")
      staged_order = []
      for item in original["order"]:
        if item["type"] == "group" and item["id"] in created:
          staged_order.append({"type": "group", "id": created[item["id"]]})
        staged_order.append(item)
      _unpublished_quiz(course, quiz_id)
      result["phase"] = "reorder_requested"
      save()
      _reorder(course, quiz_id, staged_order)
      staged = _state(course, quiz_id)
      _verify_staged(staged, original, created, staged_order)
      if any(not _matches(group, expected_new[group["id"]]) for group in staged["groups"] if group["id"] in expected_new):
        raise RollForwardError("Replacement group verification failed")
      for row in rows:
        _validate_target(course, row)
      for old_id in created:
        _unpublished_quiz(course, quiz_id)
        result.update(phase="delete_requested", pending_original_group=old_id)
        save()
        deletion_attempted = True
        _delete_group(course, quiz_id, old_id)
        result["deleted_originals"].append(old_id)
        save()
      final_order = [item for item in staged_order if not (item["type"] == "group" and item["id"] in created)]
      result["phase"] = "final_reorder_requested"
      save()
      _unpublished_quiz(course, quiz_id)
      _reorder(course, quiz_id, final_order)
      final = _state(course, quiz_id)
      if final["order"] != final_order or final["settings"] != original["settings"]:
        raise RollForwardError("Final quiz order, points, question count, or settings failed verification")
      expected_groups = {g["id"]: g for g in original["groups"] if g["id"] not in created}
      expected_groups.update(expected_new)
      if set(expected_groups) != {g["id"] for g in final["groups"]} or any(not _matches(g, expected_groups[g["id"]]) for g in final["groups"]):
        raise RollForwardError("Final bank group verification failed")
      if [{k: v for k, v in q.items() if k != "position"} for q in final["questions"]] != [
          {k: v for k, v in q.items() if k != "position"} for q in original["questions"]]:
        raise RollForwardError("Final question membership verification failed")
      result.update(status="updated", phase="verified")
      save()
    except (Exception, KeyboardInterrupt) as exc:
      result["error"] = str(exc) or type(exc).__name__
      result["status"] = "manual_review_required"
      if not deletion_attempted and not ambiguous_create:
        try:
          _unpublished_quiz(course, quiz_id)
          for new_id in created.values():
            _delete_group(course, quiz_id, new_id)
          if created:
            recovered = _state(course, quiz_id)
            originals = {group["id"]: group for group in original["groups"]}
            if (recovered["order"] == original["order"]
                and set(originals) == {g["id"] for g in recovered["groups"]}
                and all(_matches(g, originals[g["id"]]) for g in recovered["groups"])):
              _reorder(course, quiz_id, original["order"])
          if _state(course, quiz_id) == original:
            result["status"] = "originals_preserved"
        except Exception as recovery_error:
          result["recovery_error"] = str(recovery_error)
      journal["status"] = "stopped"
      save()
      if isinstance(exc, KeyboardInterrupt):
        raise
      break
  else:
    journal["status"] = "complete"
  save()
  return journal
