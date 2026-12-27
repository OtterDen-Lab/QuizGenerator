"""Serializable regions from the final Typst layout, for aligned exam scans."""


def iter_question_entries(exam_dict: dict):
  """Yield every question definition in a quiz YAML document, including group members."""
  questions = exam_dict.get("questions")
  if isinstance(questions, list):
    for entry in questions:
      if isinstance(entry, dict):
        yield entry
    return
  if not isinstance(questions, dict):
    return
  for question_definitions in questions.values():
    if not isinstance(question_definitions, dict):
      continue
    for q_name, q_data in question_definitions.items():
      if q_name == "_config":
        continue
      if not isinstance(q_data, dict):
        continue
      group_config = q_data.get("_config", {}) or {}
      if group_config.get("group", False):
        for group_name, group_data in q_data.items():
          if group_name == "_config":
            continue
          if isinstance(group_data, dict):
            yield group_data
      else:
        yield q_data


def collect_scan_layout(metadata: list[dict]) -> dict:
  questions = {}
  for item in metadata:
    value = item["value"]
    if value["kind"] == "answer_slot":
      # Answer positions depend on the seed; QuizGenerator.answer_layout computes them on demand.
      continue
    number = value["number"]
    question = questions.setdefault(number, {
      "number": number, "name": value["name"], "question_id": value.get("question_id", ""), "regions": [], "qr_regions": [],
      "boundary_status": "allocated",
    })
    if value["kind"] == "unsupported":
      question["boundary_status"] = "unsupported_legacy_spacing"
      continue
    region = {key: value[key] for key in ("page", "left", "top", "right", "bottom")}
    # Numerical roundoff at page edges should not produce invalid crop bounds.
    for key in ("left", "top", "right", "bottom"):
      region[key] = round(max(0.0, min(1.0, region[key])), 10)
    target = "qr_regions" if value["kind"] == "qr" else "regions"
    question[target].append(region)
  return {"questions": [questions[number] for number in sorted(questions)]}


def attach_shared_scan_layout(entries: list[dict], layout: dict) -> None:
  """Attach placements by stable question ID, checking copies before sharing bounds.

  One YAML definition may repeat or expand into multiple printed questions, so
  its layout contains a list of numbered placements. Seed and PDF identifiers
  are deliberately absent: these bounds must hold across all generated copies.
  """
  by_id = {}
  for entry in entries:
    question_id = str(entry["question_id"])
    if question_id in by_id:
      raise ValueError(f"Duplicate question_id '{question_id}' prevents attaching scan layout.")
    by_id[question_id] = entry
  placements = {}
  for question in layout["questions"]:
    question_id = question["question_id"]
    if question_id not in by_id:
      raise ValueError(f"Cannot attach scan layout for unknown question_id '{question_id}'.")
    placements.setdefault(question_id, []).append({
      key: question[key] for key in ("number", "boundary_status", "regions", "qr_regions")
    })
  for question_id, items in placements.items():
    shared = {
      "version": 1, "coordinates": "page_fraction_top_left", "placements": items,
    }
    entry = by_id[question_id]
    if "scan_layout" in entry and entry["scan_layout"] != shared:
      raise ValueError(
        f"Scan bounds differ between generated copies for question_id '{question_id}'. "
        "A shared question layout requires identical question and QR positions."
      )
    entry["scan_layout"] = shared
