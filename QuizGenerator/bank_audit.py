"""Read-only inventory of Classic Quiz references to older library banks."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from importlib.metadata import version

from canvasapi.exceptions import CanvasException
from packaging.version import InvalidVersion, Version
from requests import RequestException

from QuizGenerator.question_banks import QuestionBanks

_API_ERRORS = (CanvasException, RequestException, ValueError, KeyError, TypeError)


def _parse_bank(bank):
  code_version, separator, identity = bank["title"].partition(" : ")
  if not separator:
    return None
  registered_name, _, configuration = identity.partition(" : ")
  if not re.fullmatch(r"[A-Za-z0-9_.-]+", registered_name):
    return None
  try:
    parsed_version = Version(code_version)
  except InvalidVersion:
    return None
  return {
    "id": bank["id"], "title": bank["title"], "version": code_version,
    "class": registered_name, "configuration": configuration or None,
    "question_count": bank.get("assessment_question_count"),
    "identity": identity,
  }, parsed_version


def audit_question_banks(course, *, minimum_size: int = 100) -> dict:
  """Scan bank metadata and group references; never fetch question bodies or write."""
  if minimum_size < 1:
    raise ValueError("Minimum bank size must be at least 1")
  target = version("QuizGenerator")
  target_version = Version(target)
  report = {
    "schema_version": 1, "generated_at": datetime.now(timezone.utc).isoformat(),
    "course_id": course.id, "target_version": target,
    "minimum_bank_size": minimum_size, "complete": True,
    "scope": "Active course-local versioned banks and Classic Quiz group references",
    "banks_seen": 0, "unmanaged_banks": [], "older_banks": [],
    "quiz_scan_skipped": False, "quizzes_seen": 0, "quizzes_scanned": 0,
    "groups_seen": 0, "references": [], "errors": [],
  }

  def record_error(stage, exc, **context):
    report["complete"] = False
    report["errors"].append({"stage": stage, **context, "message": str(exc)})

  try:
    banks = QuestionBanks(course, size=minimum_size)._list()
  except _API_ERRORS as exc:
    record_error("banks", exc)
    return report
  report["banks_seen"] = len(banks)
  older = {}
  replacements = {}
  for bank in banks:
    parsed = _parse_bank(bank)
    if parsed is None:
      report["unmanaged_banks"].append({"id": bank["id"], "title": bank["title"]})
      continue
    snapshot, bank_version = parsed
    if bank_version < target_version:
      older[bank["id"]] = snapshot
    elif bank_version == target_version:
      replacements.setdefault(snapshot["identity"], []).append(snapshot)
  report["older_banks"] = sorted(older.values(), key=lambda bank: bank["id"])
  if not older:
    report["quiz_scan_skipped"] = True
    return report

  try:
    # PaginatedList streams quiz pages; one lightweight groups request per quiz.
    for quiz in course.get_quizzes():
      report["quizzes_seen"] += 1
      try:
        groups = course._requester.request(
          "GET", f"courses/{course.id}/quizzes/{quiz.id}/groups",
        ).json()["quiz_groups"]
        if not isinstance(groups, list):
          raise ValueError("Canvas returned a non-list quiz_groups response")
        rows = []
        for group in groups:
          if not isinstance(group, dict):
            raise ValueError("Canvas returned a non-object quiz group")
          bank_id = group.get("assessment_question_bank_id")
          if bank_id not in older:
            continue
          old = older[bank_id]
          candidates = sorted(replacements.get(old["identity"], []), key=lambda bank: bank["id"])
          required = max(minimum_size, group["pick_count"])
          selected = candidates[0] if len(candidates) == 1 else None
          if not candidates:
            status = "missing"
          elif len(candidates) > 1:
            status = "ambiguous"
          elif selected["question_count"] is None:
            status = "unknown_size"
          elif selected["question_count"] < required:
            status = "undersized"
          else:
            status = "available"
          rows.append({
            "quiz_id": quiz.id, "quiz_title": quiz.title,
            "quiz_url": getattr(quiz, "html_url", None),
            "published": getattr(quiz, "published", None),
            "group_id": group["id"], "group_name": group.get("name"),
            "position": group.get("position"), "pick_count": group["pick_count"],
            "question_points": group["question_points"], "old_bank": old,
            "replacement_status": status, "required_count": required,
            "expected_title": f"{target} : {old['identity']}",
            "replacement": selected, "replacement_candidates": candidates,
          })
        report["references"].extend(rows)
        report["quizzes_scanned"] += 1
        report["groups_seen"] += len(groups)
      except _API_ERRORS as exc:
        record_error("groups", exc, quiz_id=quiz.id, quiz_title=quiz.title)
  except _API_ERRORS as exc:
    # Keep earlier results if fetching a later quiz page fails.
    record_error("quizzes", exc)
  report["references"].sort(key=lambda row: (row["quiz_id"], row["position"] or 0, row["group_id"]))
  return report


def format_bank_audit(report: dict) -> str:
  """Render a compact report while keeping the JSON inventory authoritative."""
  state = "complete" if report["complete"] else "INCOMPLETE"
  lines = [f"Bank audit {state}: course {report['course_id']}, target {report['target_version']}",
           f"{len(report['older_banks'])} older banks; {report['quizzes_scanned']}/{report['quizzes_seen']} quizzes scanned; "
           f"{len(report['references'])} older-bank references."]
  if report["quiz_scan_skipped"]:
    lines.append("No older library banks found; quiz scan skipped.")
  for row in report["references"]:
    lines.append(f"{row['quiz_title']} (quiz {row['quiz_id']}) / {row['group_name']} (group {row['group_id']})")
    lines.append(f"  Old: {row['old_bank']['title']} [bank {row['old_bank']['id']}]")
    lines.append(f"  Replacement: {row['replacement_status']} — {row['expected_title']}")
    for bank in row["replacement_candidates"]:
      lines.append(f"    Bank {bank['id']}: {bank['question_count']} questions; requires {row['required_count']}")
    lines.append(f"  Picks {row['pick_count']}; {row['question_points']} points each; published={row['published']}")
    if row["quiz_url"]:
      lines.append(f"  {row['quiz_url']}")
  if report["unmanaged_banks"]:
    lines.append(f"{len(report['unmanaged_banks'])} banks have unrecognized names and were excluded from version matching.")
  for error in report["errors"]:
    lines.append(f"ERROR ({error['stage']}, quiz {error.get('quiz_id', '-')}): {error['message']}")
  return "\n".join(lines)
