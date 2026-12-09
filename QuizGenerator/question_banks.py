"""Versioned, course-local Classic Quiz banks for premade question configurations."""
from __future__ import annotations

import hashlib
import json
import logging
import tempfile
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from canvasapi.util import combine_kwargs

from QuizGenerator.generation.question import QuestionGroup, QuestionRegistry
from QuizGenerator.generation.quiz import Quiz
from QuizGenerator.qti_export import (
  QtiUploadError,
  export_qti_package,
  upload_qti_package,
)

log = logging.getLogger(__name__)

# Metadata excluded from a bank's generation configuration.
_PRESENTATION_OPTIONS = {
  "name", "points_value", "points", "class", "topic", "tags", "spacing",
  "questions_per_page", "extra_pages", "show_pdf_aids",
  "rng_seed_offset",
}


def _question_request(question) -> tuple[str | None, dict, str | None]:
  if isinstance(question, QuestionGroup):
    return None, {}, "YAML question groups use inline selection semantics"
  options = getattr(question, "registry_options", None)
  if options is None:
    return None, {}, "question has no registered construction options"
  module = type(question).__module__
  if not module.startswith("QuizGenerator.generation.premade_questions."):
    return None, {}, "custom question classes are not managed as versioned banks"
  if module == "QuizGenerator.generation.premade_questions.basic":
    return None, {}, "patchwork questions (FromText, FromYaml, FromGenerator) use inline uploads"
  diagnostics = sorted(key for key in (
    "body_length", "explanation_length", "canvas_suppress_parts",
  ) if key in question.extra_attrs)
  if diagnostics:
    return None, {}, "runtime diagnostic overrides: " + ", ".join(diagnostics)
  nested = options.get("kwargs", {})
  if not isinstance(nested, dict):
    return None, {}, "kwargs must be a mapping"
  merged = {**nested, **{key: value for key, value in options.items() if key != "kwargs"}}
  for key in ("rng_seed", "question_id", "seed_group"):
    if key in merged:
      return None, {}, f"per-question replay option: {key}"
  if merged.get("rng_seed_offset", 0) != 0:
    return None, {}, "nonzero rng_seed_offset requires inline generation"
  configuration = {key: value for key, value in merged.items() if key not in _PRESENTATION_OPTIONS}

  def validate(value, path):
    if value is None or type(value) in (str, bool, int, float):
      return
    if type(value) is list:
      for index, item in enumerate(value):
        validate(item, f"{path}[{index}]")
      return
    if type(value) is dict and all(type(key) is str for key in value):
      for key, item in value.items():
        validate(item, f"{path}.{key}")
      return
    raise ValueError(f"unsupported configuration at {path}: {type(value).__name__}")

  try:
    validate(configuration, "options")
    # Round-trip to snapshot mutable options and reject non-finite numbers.
    configuration = json.loads(json.dumps(configuration, sort_keys=True, allow_nan=False))
  except (TypeError, ValueError, RecursionError) as exc:
    return None, {}, f"configuration cannot be fingerprinted: {exc}"
  return question.registered_name, configuration, None


def bank_class_name(question) -> str | None:
  """Return the canonical class name for a bankable question."""
  return _question_request(question)[0]


def _bank_title(code_version: str, registered_name: str, configuration: dict) -> str:
  title = f"{code_version} : {registered_name}"
  if configuration:
    # JSON values preserve scalar types and sort nested mappings as well.
    summary = ",".join(
      f"{key if key.isidentifier() else json.dumps(key)}="
      + json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
      for key, value in sorted(configuration.items())
    )
    title += f" : {summary}"
  return title


class QuestionBanks:
  def __init__(self, course, *, size: int = 100):
    if size < 1:
      raise ValueError("Bank size must be at least 1")
    self.course = course
    self.size = size
    self.version = version("QuizGenerator")
    self._banks = None

  def _list(self):
    banks = []
    page = 1
    seen_ids = set()
    seen_links = set()
    endpoint = urljoin(self.course._requester.base_url, "question_banks")
    next_url = None
    log.info("Listing Canvas question banks for course %s", self.course.id)
    while True:
      log.info("Fetching question bank page %s (%s active banks collected)", page, len(banks))
      if next_url is None:
        response = self.course._requester.request(
          "GET", "question_banks",
          _kwargs=combine_kwargs(context_type="Course", context_id=self.course.id,
                                 include_question_count=True, per_page=100),
        )
      else:
        response = self.course._requester.request("GET", _url=next_url)
      batch = response.json()
      if not isinstance(batch, list):
        raise QtiUploadError("Canvas question bank listing returned a non-list response")
      ids = {bank["id"] for bank in batch}
      if batch and not ids - seen_ids:
        raise QtiUploadError(f"Canvas question bank pagination repeated banks without progress on page {page}")
      banks.extend(bank for bank in batch
                   if bank["id"] not in seen_ids and bank.get("workflow_state") == "active")
      seen_ids.update(ids)
      log.info("Received %s banks on page %s; %s active banks collected", len(batch), page, len(banks))
      # Response size is not a pagination signal: some Canvas deployments
      # return the entire bank list and ignore page/per_page parameters.
      link = response.links.get("next")
      if not link:
        log.info("Finished listing %s active question banks", len(banks))
        return banks
      next_url = urljoin(endpoint, link["url"])
      expected, actual = urlsplit(endpoint), urlsplit(next_url)
      if (actual.scheme, actual.netloc, actual.path) != (expected.scheme, expected.netloc, expected.path):
        raise QtiUploadError("Canvas question bank pagination returned an unexpected destination")
      if next_url in seen_links:
        raise QtiUploadError("Canvas question bank pagination repeated a next-page link")
      seen_links.add(next_url)
      page += 1

  def inspect(self, question) -> dict:
    """Plan one upload without creating a bank, migration, or quiz."""
    registered_name, configuration, reason = _question_request(question)
    row = {"question": question.name, "class": registered_name,
           "configuration": configuration, "title": None, "bank_id": None,
           "count": 0, "required": self.size, "additional": 0, "reason": reason}
    if reason:
      return {**row, "action": "inline"}
    title = _bank_title(self.version, registered_name, configuration)
    # Keep the full configuration visible; never truncate it into an ambiguous
    # name when Canvas stores the bank title in its bounded string column.
    if len(title) > 255:
      return {**row, "action": "inline", "reason":
              "readable bank title exceeds 255 characters; simplify the configuration"}
    if self._banks is None:
      self._banks = self._list()
    matching = [bank for bank in self._banks if bank["title"] == title]
    sufficient = [bank for bank in matching if bank.get("assessment_question_count", 0) >= self.size]
    row["title"] = title
    if sufficient:
      chosen = max(sufficient, key=lambda bank: (bank["assessment_question_count"], -bank["id"]))
      return {**row, "action": "reuse", "bank_id": chosen["id"],
              "count": chosen["assessment_question_count"]}
    if len(matching) > 1:
      return {**row, "action": "ambiguous", "reason":
              f"Multiple undersized banks named {title!r}; resolve duplicates before importing"}
    existing = matching[0] if matching else None
    count = existing.get("assessment_question_count", 0) if existing else 0
    return {**row, "action": "grow" if existing else "create",
            "bank_id": existing["id"] if existing else None,
            "count": count, "additional": self.size - count}

  def ensure(self, question) -> int | None:
    plan = self.inspect(question)
    if plan["action"] == "inline":
      log.info("Inline upload for %s: %s", question.name, plan["reason"])
      return None
    if plan["action"] == "ambiguous":
      raise QtiUploadError(plan["reason"])
    registered_name, configuration, title = plan["class"], plan["configuration"], plan["title"]
    if plan["action"] == "reuse":
      log.info("Reusing question bank %s (%s questions)", title, plan["count"])
      return plan["bank_id"]
    existing_id, count = plan["bank_id"], plan["count"]
    settings = {"question_bank_id": existing_id} if existing_id is not None else {"question_bank_name": title}
    configured_question = QuestionRegistry.create(registered_name, name=registered_name, points_value=1, **configuration)
    bank_quiz = Quiz(title, [configured_question], practice=False)
    log.info("Preparing question bank %s (%s additional candidates)", title, self.size - count)
    with tempfile.TemporaryDirectory(prefix="quizgen-bank-") as temporary:
      package = export_qti_package(
        bank_quiz, variations=self.size - count, base_seed=count,
        output_path=Path(temporary) / "bank.zip", bank_only=True,
        bank_title=title,
        # AssessmentQuestionImporter maps this alias to question_bank_id.
        # Match CC::CCHelper.create_key(title, "assessment_question_bank").
        bank_migration_id=(
          "i" + hashlib.md5(("assessment_question_bank" + title).encode()).hexdigest()
          if existing_id is not None else None
        ),
      )
      upload_qti_package(self.course, package, settings=settings)
    self._banks = self._list()
    sufficient = [bank for bank in self._banks if bank["title"] == title
                  and bank.get("assessment_question_count", 0) >= self.size
                  and (existing_id is None or bank["id"] == existing_id)]
    if len(sufficient) != 1:
      observed = [f"id={bank['id']}: {bank.get('assessment_question_count', 'unknown')} questions"
                  for bank in self._banks if bank["title"] == title]
      raise QtiUploadError(
        f"Import did not produce one verified bank {title!r} with at least {self.size} questions. "
        f"Observed: {', '.join(observed) or 'no matching banks'}"
      )
    return sufficient[0]["id"]


def question_bank_status(path, course, *, size: int = 100) -> list[dict]:
  """Read the banks needed by a YAML file and report the planned actions."""
  banks = QuestionBanks(course, size=size)
  return [{"quiz": quiz.name, **banks.inspect(question)}
          for quiz in Quiz.from_yaml(path) for question in quiz.questions]


def prepare_question_banks(path, course, *, size: int = 100) -> None:
  """Prepare banks required by a YAML definition, without creating quizzes."""
  banks = QuestionBanks(course, size=size)
  for quiz in Quiz.from_yaml(path):
    for question in quiz.questions:
      banks.ensure(question)
