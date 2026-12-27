"""Where each answer was printed on an exam, paired with what it should contain.

Answer positions depend on the seed (prompt length, table size, which cell is
left blank), so they are not stored in the replay YAML. Instead, give the seeds
of an exam copy's questions (from its QR codes) and they are laid out again
with Typst:

    from QuizGenerator.answer_layout import answer_layouts_for_exam

    layouts = answer_layouts_for_exam(
      [{"question_id": "6db0c15d7c02", "seed": 1390851128, "question_number": 1}, ...],
      yaml_path="quiz_replay.yaml",
    )
    for question in layouts:
      for answer in question["answers"]:
        answer["box"], answer["accepted"]   # where to look, what counts as correct

Every answer has a slot ID ("a0", "a1", ...; matrix cells are "a2.0.1") in the
order the question collects its answers; regeneration results use the same IDs.
All requested questions share one Typst run, so request a whole exam copy (or
several) at once and cache the result.

Only questions with ``questions_per_page`` are supported: their allocated region
is the frame of reference, and boxes are fractions of it unless
``absolute=True``.

CLI:
    python -m QuizGenerator.answer_layout --yaml quiz_replay.yaml --seeds seeds.json \
        --output layouts.json --png-dir blanks/
"""

import copy
import json
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import typer

import QuizGenerator.generation.contentast as ca
from QuizGenerator.generation.scan_layout import iter_question_entries

log = logging.getLogger(__name__)

# Page geometry from ca.Document.TYPST_HEADER (us-letter, 1.5cm margins).
PAGE_WIDTH_PT = 612.0
PAGE_HEIGHT_PT = 792.0
PAGE_MARGIN_PT = 1.5 / 2.54 * 72

REGION_COORDINATES = "region_fraction_top_left"
PAGE_COORDINATES = "page_fraction_top_left"
BOX_KEYS = ("left", "top", "right", "bottom")


# ---------------------------------------------------------------------------
# Expected values
# ---------------------------------------------------------------------------

def describe_answers(answers: list[ca.Answer]) -> list[dict[str, Any]]:
  """JSON-safe description of each answer slot: expected value and accepted variants.

  Matrix answers are listed followed by one entry per cell (with ``parent`` set),
  because each cell is a separate blank on the page.
  """
  described = []
  for answer in answers:
    described.append(_describe_answer(answer))
    for row in getattr(answer, "data", None) or []:
      if not isinstance(row, (list, tuple)):
        continue
      for cell in row:
        if isinstance(cell, ca.Answer):
          described.append(_describe_answer(cell, parent=answer.slot_id))
  return described


def _describe_answer(answer: ca.Answer, parent: str | None = None) -> dict[str, Any]:
  try:
    canvas_answers = answer.get_for_canvas()
  except Exception as exc:  # A broken variant list should not hide the rest of the key.
    log.warning("Could not list accepted answers for slot %s: %s", answer.slot_id, exc)
    canvas_answers = []

  accepted: list[str] = []
  incorrect: list[str] = []
  for item in canvas_answers:
    text = item.get("answer_text", item.get("answer_match_right"))
    if text is None:
      continue
    target = accepted if item.get("answer_weight", 100) > 0 else incorrect
    if str(text) not in target:
      target.append(str(text))

  try:
    display = str(answer.get_display_string())
  except Exception:
    display = str(answer.value)
  if not accepted and answer.correct and answer.value is not None:
    # PDF-only answers are never sent to Canvas, so they have no variant list.
    accepted = [display]

  info: dict[str, Any] = {
    "slot": answer.slot_id,
    "label": answer.label or "",
    "unit": answer.unit or "",
    "answer_type": type(answer).__name__,
    "kind": answer.kind.value,
    "correct": bool(answer.correct),
    "display": display,
    "accepted": accepted,
  }
  if incorrect:
    info["incorrect_options"] = incorrect
  if answer.tolerance is not None:
    info["tolerance"] = float(answer.tolerance)
  if isinstance(answer, ca.MatchingAnswer):
    info["prompt"] = answer.answer_match_left
  if parent is not None:
    info["parent"] = parent
  return info


# ---------------------------------------------------------------------------
# Laying questions out again
# ---------------------------------------------------------------------------

def _find_question_entry(docs: list[dict], question_id: str) -> dict | None:
  for doc in docs:
    if not isinstance(doc, dict):
      continue
    for entry in iter_question_entries(doc):
      if str(entry.get("question_id", "")) == str(question_id):
        return entry
  return None


def _choose_placement(entry: dict | None, question_number: int | None) -> dict | None:
  placements = ((entry or {}).get("scan_layout") or {}).get("placements", [])
  allocated = [p for p in placements if p.get("boundary_status") == "allocated" and p.get("regions")]
  if question_number is not None:
    for placement in allocated:
      if placement.get("number") == question_number:
        return placement
  return allocated[0] if allocated else None


def _region_size_pt(placement: dict | None, questions_per_page: int) -> tuple[float, float]:
  if placement is not None:
    region = placement["regions"][0]
    return ((region["right"] - region["left"]) * PAGE_WIDTH_PT,
            (region["bottom"] - region["top"]) * PAGE_HEIGHT_PT)
  # No stored question region: assume a page without the title block.
  return (PAGE_WIDTH_PT - 2 * PAGE_MARGIN_PT,
          (PAGE_HEIGHT_PT - 2 * PAGE_MARGIN_PT) / questions_per_page)


def _to_page(box: dict, region: dict) -> dict:
  width = region["right"] - region["left"]
  height = region["bottom"] - region["top"]
  return {
    "page": region["page"],
    "left": region["left"] + box["left"] * width,
    "top": region["top"] + box["top"] * height,
    "right": region["left"] + box["right"] * width,
    "bottom": region["top"] + box["bottom"] * height,
  }


def answer_layouts_for_exam(
  seeds: list[dict],
  *,
  yaml_path: str | None = None,
  yaml_text: str | None = None,
  yaml_docs: list[dict] | None = None,
  absolute: bool = False,
  blank_png: bool = False,
  ppi: int = 150,
  show_pdf_aids: bool = True,
  work_dir: str | None = None,
) -> list[dict[str, Any]]:
  """Answer boxes paired with expected answers, for the given question seeds.

  ``seeds`` lists the questions of an exam copy, as decoded from its QR codes:
  ``{"question_id": str, "seed": int, "question_number": int}``.
  ``question_number`` is optional; it selects the matching placement in the
  YAML's ``scan_layout`` and prints the original number in the blank image.
  Questions from several exam copies may be mixed in one call.

  Each question is laid out alone on a page exactly the size of its allocated
  region, so boxes (and the PNG) are fractions of that region; this matches the
  printed exam as long as the questions and layout settings are unchanged. The
  region size comes from the YAML's ``scan_layout``; without it a non-first
  page is assumed (``region_source: "default"``). ``absolute=True`` reports page
  fractions instead and requires ``scan_layout``. QR codes are drawn as blank
  squares of the same size.

  Returns one result per entry in ``seeds``, in order:
      {"question_id", "seed", "question_number",
       "coordinates": "region_fraction_top_left" | "page_fraction_top_left",
       "region": {page, left, top, right, bottom} | None,   # page fractions
       "region_size_pt": {"width", "height"}, "region_source": "yaml" | "default",
       "qr_regions": [box, ...],
       "answers": [{"box": {left, top, right, bottom[, page]}, "slot", "label",
                    "unit", "display", "accepted", ...}, ...],
       "unplaced_answers": [...],   # answers not printed in the question (rare)
       "blank_png": bytes}          # only when blank_png=True

  Boxes are the printed answer lines (one text line tall); handwriting usually
  extends above and beyond them, so pad as needed.
  """
  from QuizGenerator.regenerate import (
    _find_questions_by_id,
    _load_quizzes_for_question_id,
    _load_yaml_docs,
  )

  docs = _load_yaml_docs(yaml_path=yaml_path, yaml_text=yaml_text, yaml_docs=yaml_docs)
  questions_by_id: dict[str, Any] = {}
  prepared = []
  pages = []
  for index, request in enumerate(seeds):
    question_id = str(request["question_id"])
    seed = int(request["seed"])
    question_number = request.get("question_number")

    if question_id not in questions_by_id:
      quizzes = _load_quizzes_for_question_id(copy.deepcopy(docs), question_id, source_path=yaml_path)
      questions_by_id[question_id] = _find_questions_by_id(quizzes, question_id)[0]
    question = questions_by_id[question_id]

    questions_per_page = getattr(question, "questions_per_page", None)
    if questions_per_page is None:
      raise ValueError(
        f"Question '{question_id}' does not use questions_per_page; answer layout is unavailable."
      )

    placement = _choose_placement(_find_question_entry(docs, question_id), question_number)
    if absolute and placement is None:
      raise ValueError(
        f"absolute=True needs scan_layout placements in the YAML for question '{question_id}'."
      )
    width_pt, height_pt = _region_size_pt(placement, questions_per_page)
    number = question_number if question_number is not None else (
      placement["number"] if placement is not None else 1
    )

    instance = question.instantiate(rng_seed=seed)
    if isinstance(instance, list):
      instance = instance[0]
    question_ast = question._build_question_ast(instance)
    question_ast.question_number = number
    # One question filling a region-sized page reproduces its allocated block.
    question_ast.questions_per_page = 1
    question_ast.extra_pages = 0
    marker = f"layout-request-{index}"
    question_ast.name = marker

    pages.append(
      f"\n#set page(width: {width_pt}pt, height: {height_pt}pt, margin: 0pt)\n"
      f"#question_num.update({int(number) - 1})\n"
      + question_ast.render("typst", qr_placeholder=True, show_pdf_aids=show_pdf_aids)
    )
    prepared.append({
      "marker": marker, "question_id": question_id, "seed": seed, "number": number,
      "placement": placement, "size": (width_pt, height_pt), "answers": instance.answers,
    })

  if not prepared:
    return []

  metadata, images = _run_typst(ca.Document.TYPST_HEADER + "".join(pages),
                                blank_png=blank_png, ppi=ppi, work_dir=work_dir)

  page_by_marker = {
    item["name"]: item["page"] for item in metadata
    if item.get("kind") == "answer" and item.get("name", "").startswith("layout-request-")
  }
  results = []
  for item in prepared:
    page = page_by_marker.get(item["marker"])
    if page is None:
      raise RuntimeError(f"Typst did not lay out question '{item['question_id']}' (seed {item['seed']}).")
    region = item["placement"]["regions"][0] if item["placement"] is not None else None

    def frame(box: dict) -> dict:
      # The page is the region, so page fractions are already region fractions.
      relative = {key: round(max(0.0, min(1.0, box[key])), 6) for key in BOX_KEYS}
      return _to_page(relative, region) if absolute else relative

    boxes: dict[str, dict] = {}
    qr_regions = []
    for mark in metadata:
      if mark.get("page") != page:
        continue
      if mark.get("kind") == "answer_slot":
        box = frame(mark)
        previous = boxes.get(mark["slot"])
        if previous is not None:  # The same answer printed twice: cover both.
          box = {**box, "left": min(previous["left"], box["left"]), "top": min(previous["top"], box["top"]),
                 "right": max(previous["right"], box["right"]), "bottom": max(previous["bottom"], box["bottom"])}
        boxes[mark["slot"]] = box
      elif mark.get("kind") == "qr":
        qr_regions.append(frame(mark))

    placed, unplaced = [], []
    for info in describe_answers(item["answers"]):
      box = boxes.get(info["slot"])
      if box is None:
        unplaced.append(info)
      else:
        placed.append({"box": box, **info})

    result = {
      "question_id": item["question_id"],
      "seed": item["seed"],
      "question_number": item["number"],
      "coordinates": PAGE_COORDINATES if absolute else REGION_COORDINATES,
      "region": copy.deepcopy(region),
      "region_size_pt": {"width": round(item["size"][0], 3), "height": round(item["size"][1], 3)},
      "region_source": "yaml" if item["placement"] is not None else "default",
      "qr_regions": qr_regions,
      "answers": placed,
      "unplaced_answers": unplaced,
    }
    if blank_png:
      result["blank_png"] = images[page]
    results.append(result)
  return results


def _run_typst(source: str, *, blank_png: bool, ppi: int, work_dir: str | None):
  # Snap-packaged Typst cannot read the system temp directory; callers can point
  # work_dir somewhere inside the working tree in that case.
  with tempfile.TemporaryDirectory(dir=work_dir, prefix="answer-layout-") as directory:
    source_path = Path(directory) / "layout.typ"
    source_path.write_text(source, encoding="utf-8")
    query = subprocess.run(
      ["typst", "eval", "query(<scan-layout>).map(it => it.value)", "--root", "/", "--in", str(source_path)],
      capture_output=True, text=True, timeout=120,
    )
    if query.returncode:
      raise RuntimeError(f"Typst answer layout failed: {query.stderr}")
    metadata = json.loads(query.stdout)

    images: dict[int, bytes] = {}
    if blank_png:
      pattern = Path(directory) / "page-{0p}.png"
      compiled = subprocess.run(
        ["typst", "compile", "--root", "/", "--format", "png", "--ppi", str(ppi),
         str(source_path), str(pattern)],
        capture_output=True, text=True, timeout=300,
      )
      if compiled.returncode:
        raise RuntimeError(f"Typst blank rendering failed: {compiled.stderr}")
      for path in Path(directory).glob("page-*.png"):
        images[int(path.stem.split("-")[1])] = path.read_bytes()
  return metadata, images


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _cli(
  yaml_path: str = typer.Option(..., "--yaml", help="Replay YAML that defines the questions."),
  seeds_path: str = typer.Option(
    ..., "--seeds", help='JSON list of {"question_id", "seed", "question_number"?}.'
  ),
  output: str = typer.Option("answer_layouts.json", "--output", help="Where to write the JSON results."),
  png_dir: str | None = typer.Option(None, "--png-dir", help="Also write a blank PNG of each question here."),
  ppi: int = typer.Option(150, "--ppi", help="Resolution of blank PNGs."),
  absolute: bool = typer.Option(False, "--absolute", help="Page fractions instead of region fractions."),
) -> None:
  """Answer boxes and expected answers for an exam copy's question seeds."""
  seeds = json.loads(Path(seeds_path).read_text(encoding="utf-8"))
  results = answer_layouts_for_exam(
    seeds, yaml_path=yaml_path, absolute=absolute, blank_png=png_dir is not None, ppi=ppi,
  )
  if png_dir is not None:
    Path(png_dir).mkdir(parents=True, exist_ok=True)
    for result in results:
      name = f"{result['question_number']}-{result['question_id']}-{result['seed']}.png"
      (Path(png_dir) / name).write_bytes(result.pop("blank_png"))
      result["blank_png_file"] = name
  Path(output).write_text(json.dumps(results, indent=2), encoding="utf-8")
  typer.echo(f"Wrote {len(results)} layout(s) to {output}")


def main() -> None:
  typer.run(_cli)


if __name__ == "__main__":
  main()
