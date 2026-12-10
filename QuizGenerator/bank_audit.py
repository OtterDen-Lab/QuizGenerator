"""Read-only inventory of all course question banks and local quiz usage."""
from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from io import StringIO

from canvasapi.exceptions import (
  CanvasException,
  Forbidden,
  RateLimitExceeded,
  ResourceDoesNotExist,
  Unauthorized,
)
from canvasapi.util import combine_kwargs
from packaging.version import InvalidVersion, Version
from requests import RequestException
from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from QuizGenerator.qti_export import QtiUploadError
from QuizGenerator.question_banks import QuestionBanks

_API_ERRORS = (CanvasException, RequestException, ValueError, KeyError, TypeError, QtiUploadError)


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


def _replacement(bank, required, replacements, target_version):
  """Describe existing roll-forward targets without inferring content changes."""
  if not bank["managed"]:
    return "unmanaged", [], None
  bank_version = Version(bank["version"])
  if bank_version == target_version:
    return "current", [], None
  if bank_version > target_version:
    return "newer", [], None
  candidates = sorted(replacements.get(bank["identity"], []), key=lambda item: item["id"])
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
  return status, candidates, selected


def audit_question_banks(course, *, minimum_size: int = 100) -> dict:
  """Inventory all course banks and their Classic Quiz group references."""
  if minimum_size < 1:
    raise ValueError("Minimum bank size must be at least 1")
  target = version("QuizGenerator")
  target_version = Version(target)
  report = {
    "schema_version": 2, "generated_at": datetime.now(timezone.utc).isoformat(),
    "course_id": course.id, "target_version": target,
    "minimum_bank_size": minimum_size, "complete": True,
    "scope": "All active course-local banks and local Classic Quiz group references; cross-course usage is not checked",
    "banks_seen": 0, "banks": [], "unmanaged_banks": [], "older_banks": [],
    "quiz_scan_skipped": False, "quizzes_seen": 0, "quizzes_scanned": 0,
    "groups_seen": 0, "references": [], "unlisted_references": [], "errors": [],
    "link_checks": [], "broken_references": [], "unverified_references": [],
    "bank_links_complete": False,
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
  inventory = {}
  replacements = {}
  for bank in banks:
    parsed = _parse_bank(bank)
    if parsed is None:
      snapshot = {"id": bank["id"], "title": bank["title"], "version": None,
                  "class": None, "configuration": None, "identity": None,
                  "question_count": bank.get("assessment_question_count"), "managed": False}
      report["unmanaged_banks"].append(snapshot)
    else:
      snapshot, bank_version = parsed
      snapshot["managed"] = True
      if bank_version < target_version:
        report["older_banks"].append(snapshot)
      elif bank_version == target_version:
        replacements.setdefault(snapshot["identity"], []).append(snapshot)
    inventory[snapshot["id"]] = snapshot

  try:
    # Every quiz must be checked, even if no old or managed banks exist.
    for quiz in course.get_quizzes():
      report["quizzes_seen"] += 1
      try:
        groups = course._requester.request(
          "GET", f"courses/{course.id}/quizzes/{quiz.id}/groups",
        ).json()["quiz_groups"]
        if not isinstance(groups, list):
          raise ValueError("Canvas returned a non-list quiz_groups response")
        rows, unlisted = [], []
        for group in groups:
          if not isinstance(group, dict):
            raise ValueError("Canvas returned a non-object quiz group")
          bank_id = group.get("assessment_question_bank_id")
          if bank_id is None:
            continue
          usage = {
            "quiz_id": quiz.id, "quiz_title": quiz.title,
            "quiz_url": getattr(quiz, "html_url", None),
            "published": getattr(quiz, "published", None),
            "group_id": group["id"], "group_name": group.get("name"),
            "position": group.get("position"), "pick_count": group["pick_count"],
            "question_points": group["question_points"], "bank_id": bank_id,
          }
          if bank_id not in inventory:
            unlisted.append(usage)
            continue
          snapshot = inventory[bank_id]
          required = max(minimum_size, group["pick_count"])
          status, candidates, selected = _replacement(snapshot, required, replacements, target_version)
          rows.append({**usage, "bank": snapshot,
            "replacement_status": status, "required_count": required,
            "expected_title": f"{target} : {snapshot['identity']}" if snapshot["managed"] else None,
            "replacement": selected, "replacement_candidates": candidates,
          })
        report["references"].extend(rows)
        report["unlisted_references"].extend(unlisted)
        report["quizzes_scanned"] += 1
        report["groups_seen"] += len(groups)
      except _API_ERRORS as exc:
        record_error("groups", exc, quiz_id=quiz.id, quiz_title=quiz.title)
  except _API_ERRORS as exc:
    record_error("quizzes", exc)

  # The inventory already confirms active local banks. Fetch only unlisted
  # IDs, once per distinct ID, to distinguish valid external banks from issues.
  looked_up = {}
  for usage in report["references"] + report["unlisted_references"]:
    bank_id = usage["bank_id"]
    if bank_id in inventory:
      local = inventory[bank_id]
      resolved = {"title": local["title"], "workflow_state": "active",
                  "assessment_question_count": local["question_count"]}
    else:
      if bank_id not in looked_up:
        try:
          resolved = course._requester.request(
            "GET", f"question_banks/{bank_id}",
            _kwargs=combine_kwargs(include_question_count=True),
          ).json()
          if not isinstance(resolved, dict) or resolved.get("id") != bank_id:
            raise ValueError("Canvas returned unexpected bank details")
          looked_up[bank_id] = resolved
        except ResourceDoesNotExist:
          looked_up[bank_id] = {"lookup_status": "not_found", "reason":
                                "Bank not found (404); it may be missing or hidden by permissions"}
        except RateLimitExceeded as exc:
          record_error("bank_link", exc, bank_id=bank_id)
          looked_up[bank_id] = {"lookup_status": "lookup_failed", "reason": "Bank lookup was rate limited"}
        except (Forbidden, Unauthorized):
          looked_up[bank_id] = {"lookup_status": "inaccessible", "reason":
                                "Bank access denied; existence and usability cannot be confirmed"}
        except _API_ERRORS as exc:
          record_error("bank_link", exc, bank_id=bank_id)
          looked_up[bank_id] = {"lookup_status": "lookup_failed", "reason": "Bank lookup failed: " + str(exc)}
      resolved = looked_up[bank_id]
    status, broken = resolved.get("lookup_status"), None
    reason = resolved.get("reason")
    count = resolved.get("assessment_question_count")
    if not status:
      state = resolved.get("workflow_state")
      if state == "deleted":
        status, broken, reason = "deleted", True, "Referenced bank is deleted"
      elif state != "active":
        status, reason = "unknown_state", "Bank is not confirmed active"
      elif type(count) is not int:
        status, reason = "unknown_size", "Bank is active, but its question count is unavailable"
      elif count < usage["pick_count"]:
        status, broken = "insufficient_questions", True
        reason = f"Group picks {usage['pick_count']}, but the bank has only {count} active questions"
      else:
        status, broken, reason = "healthy", False, "Bank is active and can supply the group's pick count"
    health = {"bank_link_status": status, "bank_link_broken": broken,
              "bank_link_reason": reason, "resolved_bank_title": resolved.get("title"),
              "resolved_bank_count": count}
    usage.update(health)
    check = {key: usage[key] for key in ("quiz_id", "quiz_title", "quiz_url", "group_id", "group_name", "bank_id", "pick_count")}
    check.update(health)
    report["link_checks"].append(check)
    if broken is True:
      report["broken_references"].append(check)
    elif broken is None:
      report["unverified_references"].append(check)
  report["bank_links_complete"] = report["complete"] and not report["unverified_references"]

  by_bank = defaultdict(list)
  for row in report["references"]:
    by_bank[row["bank_id"]].append(row)
  for bank_id, snapshot in sorted(inventory.items()):
    uses = by_bank[bank_id]
    quizzes = {use["quiz_id"]: {key: use[key] for key in
               ("quiz_id", "quiz_title", "quiz_url", "published")} for use in uses}
    required = max([minimum_size, *(use["pick_count"] for use in uses)])
    status, candidates, selected = _replacement(snapshot, required, replacements, target_version)
    can_roll_forward = status == "available"
    if status == "unknown_size" or (can_roll_forward and not report["complete"]):
      can_roll_forward = None
    if uses:
      deletion_status, deletion_reason = "in_use", "Referenced by local quiz groups"
      can_safely_delete = False
    elif not report["complete"]:
      deletion_status, deletion_reason = "unknown", "Usage scan is incomplete"
      can_safely_delete = None
    else:
      deletion_status = "candidate"
      deletion_reason = "No local group references found; cross-course references and other retention needs require review"
      can_safely_delete = None
    report["banks"].append({**snapshot, "use_count": len(uses), "quiz_count": len(quizzes),
      "quizzes": [quizzes[key] for key in sorted(quizzes)],
      "usage_complete": report["complete"], "required_count": required,
      "can_roll_forward": can_roll_forward, "replacement_status": status,
      "expected_title": f"{target} : {snapshot['identity']}" if snapshot["managed"] else None,
      "replacement": selected, "replacement_candidates": candidates,
      "can_safely_delete": can_safely_delete,
      "deletion_status": deletion_status, "deletion_reason": deletion_reason,
    })
  report["references"].sort(key=lambda row: (row["quiz_id"], row["position"] or 0, row["group_id"]))
  return report


def format_bank_audit(report: dict, *, width: int | None = None) -> str:
  """Render an inventory followed by quiz-specific update review tables."""
  output = StringIO()
  console = Console(file=output, width=width or Console().width, color_system=None)
  state = "complete" if report["complete"] else "INCOMPLETE"
  console.print(Text(f"Bank audit {state}: course {report['course_id']}, target {report['target_version']}"))
  console.print(Text(
    f"{report['banks_seen']} banks; {report['quizzes_scanned']}/{report['quizzes_seen']} quizzes scanned; "
    f"{len(report['references'])} local bank-group references."
  ))
  console.print("Uses = group references; quiz lists are deduplicated.")
  if not report["complete"]:
    console.print(Text("Counts reflect observed references only; failed scans may hide additional uses."))
  table = Table(title="All question banks", box=box.SIMPLE, show_lines=True)
  for label in ("Question bank name", "Uses", "Managed", "Can roll forward", "Referenced quizzes", "Safely delete?"):
    table.add_column(label, overflow="fold")
  for bank in report["banks"]:
    status = bank["replacement_status"]
    if bank["can_roll_forward"] is True:
      forward = f"Yes → {bank['replacement']['id']}"
    elif bank["can_roll_forward"] is None:
      forward = "Unknown (scan incomplete)" if status == "available" else "Unknown size"
    else:
      forward = "No: " + status
    deletion = {"in_use": "No: in use", "unknown": "Unknown", "candidate": "Candidate*"}[bank["deletion_status"]]
    quizzes = "\n".join(f"{q['quiz_title']} (#{q['quiz_id']})" for q in bank["quizzes"])
    table.add_row(Text(f"{bank['title']} ({bank['id']})"), Text(str(bank["use_count"])),
                  Text("Yes" if bank["managed"] else "No"), Text(forward),
                  Text(quizzes or ("None found" if report["complete"] else "None observed")), Text(deletion))
  console.print(table)
  console.print(Text("Managed = recognized QuizGenerator version/class/configuration naming convention; provenance is inferred from the name."))
  console.print(Text("* Candidate means no local group references found, not proven safe to delete. Cross-course references are not checked. No banks or quizzes are changed."))
  console.print()
  console.print(Text(
    f"Bank link checks: {len(report['link_checks'])} group references checked; "
    f"{len(report['broken_references'])} confirmed broken; "
    f"{len(report['unverified_references'])} could not be verified."
  ))
  if not report["complete"]:
    console.print("Link results cover only successfully scanned quiz groups.")
  for title, issues in (("Broken bank links — quiz groups requiring attention", report["broken_references"]),
                        ("Bank links that could not be verified — review required", report["unverified_references"])):
    if not issues:
      continue
    console.print(Text(title))
    by_quiz = defaultdict(list)
    for issue in issues:
      by_quiz[issue["quiz_id"]].append(issue)
    for quiz_id, rows in sorted(by_quiz.items()):
      console.print(Text(f"{rows[0]['quiz_title']} (quiz {quiz_id})"), soft_wrap=True)
      console.print(Text(f"Open quiz: {rows[0]['quiz_url'] or 'URL unavailable'}"), soft_wrap=True)
      problems = Table(box=box.SIMPLE, show_lines=True)
      for label in ("Group", "Bank", "Status", "Impact / next step"):
        problems.add_column(label, overflow="fold")
      for row in rows:
        problems.add_row(Text(f"{row['group_name']} ({row['group_id']})"),
                         Text(f"{row['resolved_bank_title'] or 'Unknown bank'} ({row['bank_id']})"),
                         Text(row["bank_link_status"]), Text(row["bank_link_reason"]))
      console.print(problems)
  # The inventory answers where every bank is used. The review below answers
  # which specific groups reference an older managed version, and what blocks
  # replacing them. Keep links beside their quiz instead of in a detached list.
  review_by_quiz = defaultdict(list)
  other_by_quiz = defaultdict(list)
  for row in report["references"]:
    if row["replacement_status"] in ("available", "missing", "ambiguous", "undersized", "unknown_size"):
      review_by_quiz[row["quiz_id"]].append(row)
    else:
      other_by_quiz[row["quiz_id"]].append(row)
  console.print()
  console.print("Quiz update review — older managed-bank references")
  console.print(Text("These are potential updates, not required content fixes. Only older-version groups are shown; nothing is changed."))
  if not review_by_quiz:
    console.print("No older managed-bank references observed in the scanned quizzes.")
  decisions = {
    "available": "Ready for review" if report["complete"] else "Candidate; scan incomplete",
    "missing": "Blocked: target bank missing",
    "ambiguous": "Blocked: multiple target banks",
    "undersized": "Blocked: target bank too small",
    "unknown_size": "Blocked: target size unknown",
  }
  for quiz_id, rows in sorted(review_by_quiz.items()):
    quiz = rows[0]
    published = {True: "published", False: "unpublished", None: "publication state unknown"}.get(quiz["published"], "publication state unknown")
    console.print()
    console.print(Text(f"{quiz['quiz_title']} (quiz #{quiz_id}, {published})"), soft_wrap=True)
    console.print(Text(f"Open quiz: {quiz['quiz_url'] or 'URL unavailable'}"), soft_wrap=True)
    review = Table(box=box.SIMPLE, show_lines=True)
    for label in ("Group / selection", "Current bank", "Proposed bank", "Review status"):
      review.add_column(label, overflow="fold")
    for row in rows:
      candidates = row["replacement_candidates"]
      proposed = "\n".join(
        f"{candidate['title']} ({candidate['id']}, {candidate['question_count']} questions)"
        for candidate in candidates
      ) if candidates else row["expected_title"] + " (not found)"
      if candidates:
        proposed += f"\nRequires at least {row['required_count']} questions"
      review.add_row(
        Text(f"{row['group_name']} (#{row['group_id']})\nPick {row['pick_count']}, {row['question_points']} points each"),
        Text(f"{row['bank']['title']} ({row['bank_id']})"), Text(proposed),
        Text(decisions[row["replacement_status"]]),
      )
    console.print(review)

  other_quizzes = {quiz_id: rows for quiz_id, rows in other_by_quiz.items() if quiz_id not in review_by_quiz}
  if other_quizzes:
    console.print()
    other = Table(title="Other referenced quizzes — no older managed-bank references observed", box=box.SIMPLE, show_lines=True)
    for label in ("Quiz", "Observed bank usage", "Open quiz"):
      other.add_column(label, overflow="fold")
    labels = {"current": "Current-version managed banks", "newer": "Newer-version managed banks",
              "unmanaged": "Unmanaged banks (version not assessed)"}
    for quiz_id, rows in sorted(other_quizzes.items()):
      row = rows[0]
      usages = "\n".join(labels[status] for status in sorted({r["replacement_status"] for r in rows}))
      other.add_row(Text(f"{row['quiz_title']} (#{quiz_id})"), Text(usages), Text(row["quiz_url"] or "URL unavailable"))
    console.print(other)
  healthy_external = [row for row in report["unlisted_references"] if row["bank_link_broken"] is False]
  if healthy_external:
    console.print()
    unresolved = Table(title="Unlisted bank links verified healthy", box=box.SIMPLE, show_lines=True)
    for label in ("Quiz / group", "Bank", "Link status", "Open quiz"):
      unresolved.add_column(label, overflow="fold")
    for row in healthy_external:
      unresolved.add_row(Text(f"{row['quiz_title']} (#{row['quiz_id']})\n{row['group_name']} (#{row['group_id']})"),
                         Text(f"{row['resolved_bank_title']} ({row['bank_id']})"), Text(row["bank_link_status"]),
                         Text(row["quiz_url"] or "URL unavailable"))
    console.print(unresolved)
  for error in report["errors"]:
    console.print(Text(f"ERROR ({error['stage']}, quiz {error.get('quiz_id', '-')}): {error['message']}"), soft_wrap=True)
  return output.getvalue().rstrip()
