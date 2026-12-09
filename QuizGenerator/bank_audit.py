"""Read-only inventory of Classic Quiz references to older library banks."""
from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from io import StringIO

from canvasapi.exceptions import CanvasException
from packaging.version import InvalidVersion, Version
from requests import RequestException
from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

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


def format_bank_audit(report: dict, *, width: int | None = None) -> str:
  """Render bank and usage tables without changing the underlying inventory."""
  output = StringIO()
  console = Console(file=output, width=width or Console().width, color_system=None)
  state = "complete" if report["complete"] else "INCOMPLETE"
  console.print(Text(f"Bank audit {state}: course {report['course_id']}, target {report['target_version']}"))
  console.print(Text(
    f"{len(report['older_banks'])} older banks; {report['quizzes_scanned']}/{report['quizzes_seen']} quizzes scanned; "
    f"{len(report['references'])} older-bank references."
  ))
  if not report["complete"]:
    console.print(Text("Counts reflect observed references only; failed scans may hide additional uses."))
  if report["quiz_scan_skipped"]:
    console.print("No older library banks found; quiz scan skipped.")

  by_bank = defaultdict(list)
  for row in report["references"]:
    by_bank[row["old_bank"]["id"]].append(row)
  if report["older_banks"]:
    banks = Table(title="Older banks", box=box.SIMPLE, show_lines=True)
    for label in ("Bank ID", "Version", "Class / configuration", "Questions", "Quizzes", "Replacement"):
      banks.add_column(label, overflow="fold")
    for bank in report["older_banks"]:
      uses = by_bank.get(bank["id"], [])
      statuses = sorted({row["replacement_status"] for row in uses})
      banks.add_row(
        Text(str(bank["id"])), Text(bank["version"]),
        Text(bank["class"] + "\n" + (bank["configuration"] or "default")),
        Text(str(bank["question_count"]) if bank["question_count"] is not None else "unknown"),
        Text(str(len({row["quiz_id"] for row in uses}))),
        Text("\n".join(statuses) if statuses else "Not assessed"),
      )
    console.print(banks)

  if report["references"]:
    usage = Table(title="Quiz usage", box=box.SIMPLE, show_lines=True)
    for label in ("Quiz / group", "Published", "Bank IDs old → new", "Pick / points each", "Status"):
      usage.add_column(label, overflow="fold")
    for row in report["references"]:
      replacement = row["replacement"]
      destination = str(replacement["id"]) if replacement else "—"
      published = {True: "Yes", False: "No", None: "Unknown"}.get(row["published"], "Unknown")
      usage.add_row(
        Text(f"{row['quiz_title']} (#{row['quiz_id']})\n{row['group_name']} (#{row['group_id']})"),
        Text(published), Text(f"{row['old_bank']['id']} → {destination}"),
        Text(f"{row['pick_count']} / {row['question_points']}"), Text(row["replacement_status"]),
      )
    console.print(usage)
    console.print("Bank details (full names and candidate capacities):")
    for bank_id, uses in by_bank.items():
      row = uses[0]
      console.print(Text(f"  Bank {bank_id}: {row['old_bank']['title']}"), soft_wrap=True)
      console.print(Text(f"  Target: {row['expected_title']}"), soft_wrap=True)
      for candidate in row["replacement_candidates"]:
        requirements = sorted({use["required_count"] for use in uses})
        console.print(Text(
          f"    Bank {candidate['id']}: {candidate['question_count']} questions; "
          f"required by groups: {', '.join(map(str, requirements))}"
        ), soft_wrap=True)
    console.print("Quiz links:")
    seen = set()
    for row in report["references"]:
      if row["quiz_id"] not in seen:
        seen.add(row["quiz_id"])
        console.print(Text(f"  Quiz {row['quiz_id']}: {row['quiz_url'] or 'URL unavailable'}"), soft_wrap=True)
  if report["older_banks"] and not report["references"]:
    console.print("No older-bank references observed in the scanned quizzes.")
  if report["unmanaged_banks"]:
    console.print(Text(
      f"{len(report['unmanaged_banks'])} banks have unrecognized names and were excluded from version matching."
    ))
  for error in report["errors"]:
    console.print(Text(f"ERROR ({error['stage']}, quiz {error.get('quiz_id', '-')}): {error['message']}"), soft_wrap=True)
  return output.getvalue().rstrip()
