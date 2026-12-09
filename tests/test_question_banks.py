import zipfile
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from lxml import etree

from QuizGenerator.generation.quiz import Quiz
from QuizGenerator.qti_export import QtiUploadError, export_qti_package
from QuizGenerator.question_banks import QuestionBanks, bank_class_name


def question(**options):
  return Quiz.from_exam_dicts([{
    "name": "Banks", "questions": {2: {"Evaluation": {
      "class": "math130.FunctionEvaluation", **options,
    }}},
  }])[0].questions[0]


def bank(count=100, bank_id=10):
  return {"id": bank_id, "title": "0.33.0 : functionevaluation",
          "workflow_state": "active", "assessment_question_count": count}


@pytest.fixture
def manager(monkeypatch):
  monkeypatch.setattr("QuizGenerator.question_banks.version", lambda _: "0.33.0")
  course = Mock(id=3)
  course._requester.base_url = "https://canvas.example/api/v1/"
  course._requester.request.return_value.links = {}
  return QuestionBanks(course)


def test_default_identity_and_customization():
  default = question(topic="MISC", spacing="PAGE")
  assert bank_class_name(default) == "functionevaluation"
  assert bank_class_name(question(kwargs={"max_value": 5})) == "functionevaluation"
  assert bank_class_name(question(max_value=5)) == "functionevaluation"
  seeded = question()
  seeded.registry_options["rng_seed_offset"] = 7
  assert bank_class_name(seeded) is None
  default.extra_attrs["body_length"] = 100
  assert bank_class_name(default) is None


def test_reuses_bank_and_caches_course_listing(manager):
  manager.course._requester.request.return_value.json.return_value = [bank()]
  assert manager.ensure(question()) == 10
  assert manager.ensure(question()) == 10
  manager.course._requester.request.assert_called_once()


def test_imports_missing_bank_and_verifies_count(manager, monkeypatch):
  manager._list = Mock(side_effect=[[], [bank()]])
  export = Mock(return_value="bank.zip")
  upload = Mock()
  monkeypatch.setattr("QuizGenerator.question_banks.export_qti_package", export)
  monkeypatch.setattr("QuizGenerator.question_banks.upload_qti_package", upload)
  assert manager.ensure(question()) == 10
  assert export.call_args.kwargs["bank_only"] is True
  assert export.call_args.kwargs["variations"] == 100
  assert upload.call_args.kwargs["settings"] == {"question_bank_name": bank()["title"]}


def test_grows_existing_bank_and_rejects_incomplete_import(manager, monkeypatch):
  manager._list = Mock(side_effect=[[bank(50)], [bank(75)]])
  export = Mock(return_value="bank.zip")
  upload = Mock()
  monkeypatch.setattr("QuizGenerator.question_banks.export_qti_package", export)
  monkeypatch.setattr("QuizGenerator.question_banks.upload_qti_package", upload)
  with pytest.raises(QtiUploadError, match="verified bank"):
    manager.ensure(question())
  assert export.call_args.kwargs["variations"] == 50
  assert upload.call_args.kwargs["settings"] == {"question_bank_id": 10}


def test_bank_only_qti_has_no_assessment(tmp_path):
  package = export_qti_package(
    Quiz("0.33.0 : functionevaluation", [question()], False),
    variations=2, output_path=tmp_path / "bank.zip", bank_only=True,
    bank_title="0.33.0 : functionevaluation",
  )
  with zipfile.ZipFile(package) as archive:
    path = next(n for n in archive.namelist() if n.endswith(".xml") and n != "imsmanifest.xml")
    document = etree.fromstring(archive.read(path))
  assert not document.xpath('//*[local-name()="assessment"]')
  assert len(document.xpath('//*[local-name()="objectbank"]/*[local-name()="item"]')) == 2
  assert document.xpath('//*[local-name()="qtimetadatafield"]'
                        '[*[local-name()="fieldlabel"]="bank_title"]/'
                        '*[local-name()="fieldentry"]/text()') == ["0.33.0 : functionevaluation"]


def test_upload_links_default_and_keeps_patchwork_inline(manager, monkeypatch):
  from QuizGenerator.generate import upload_quiz_to_canvas
  default, custom = question(), question(max_value=5)
  quiz = Quiz("Mixed", [default, custom], False)
  course = Mock()
  banks = SimpleNamespace(ensure=Mock(side_effect=lambda q: 10 if q is default else None))
  payloads = Mock(return_value=[{"question_text": "Custom"}])
  monkeypatch.setattr("QuizGenerator.generate._build_canvas_payloads", payloads)
  remote = upload_quiz_to_canvas(course, quiz, 2, quiet=True, question_banks=banks)
  remote.create_question_group.assert_called_once_with([{
    "name": "Evaluation", "pick_count": 1, "question_points": 2,
    "assessment_question_bank_id": 10,
  }])
  assert payloads.call_args.args[0] is custom
  course.create_question.assert_called_once()


def test_course_listing_follows_pagination(manager):
  first_page = [bank(bank_id=i) for i in range(100)]
  manager.course._requester.request.side_effect = [
    Mock(json=Mock(return_value=first_page), links={"next": {"url": "https://canvas.example/api/v1/question_banks?page=2"}}),
    Mock(json=Mock(return_value=[bank(bank_id=101)]), links={}),
  ]
  assert len(manager._list()) == 101
  assert manager.course._requester.request.call_count == 2


def test_definitive_cst_name_is_preserved():
  quiz = Quiz.from_exam_dicts([{
    "name": "CNN", "questions": {1: {"Output": {"class": "cst463.cnn.output-size"}}},
  }])[0]
  assert bank_class_name(quiz.questions[0]) == "cst463.cnn.output-size"


def test_top_up_uses_canvas_target_alias_and_reuses_grown_bank(manager, monkeypatch, tmp_path):
  original = bank(2)
  manager.size = 3
  manager._list = Mock(side_effect=[[original.copy()], [bank(3)]])
  quiz = Quiz(original["title"], [question()], False)
  initial = export_qti_package(
    quiz, variations=2, base_seed=0, output_path=tmp_path / "initial.zip",
    bank_only=True, bank_title=original["title"],
  )

  def read_document(package):
    with zipfile.ZipFile(package) as archive:
      path = next(n for n in archive.namelist() if n.endswith(".xml") and n != "imsmanifest.xml")
      return etree.fromstring(archive.read(path))

  initial_ids = set(read_document(initial).xpath('//*[local-name()="item"]/@ident'))

  def import_into_selected_bank(course, package, *, settings):
    assert settings == {"question_bank_id": original["id"]}
    document = read_document(package)
    assert not document.xpath('//*[local-name()="assessment"]')
    objectbank = document.find("{*}objectbank")
    # Canvas inserts this alias into bank_map for settings[question_bank_id].
    # Other identifiers (including absent identities rewritten by QuizImporter)
    # would create a different bank instead of growing the selected one.
    bank_map = {"i436632b736869be04fc222950b0f76d0": original["id"]}
    assert bank_map.get(objectbank.get("ident")) == settings["question_bank_id"]
    items = objectbank.findall("{*}item")
    assert len(items) == 1
    assert initial_ids.isdisjoint(item.get("ident") for item in items)

  upload = Mock(side_effect=import_into_selected_bank)
  monkeypatch.setattr("QuizGenerator.question_banks.upload_qti_package", upload)
  assert manager.ensure(question()) == original["id"]
  assert manager.ensure(question()) == original["id"]
  upload.assert_called_once()


def test_configuration_identity_is_stable_and_preserves_defaults(manager):
  manager._banks = [bank()]
  default = manager.inspect(question())
  assert default["title"] == bank()["title"]
  assert default["action"] == "reuse"
  first = manager.inspect(question(kwargs={"limits": {"low": 1, "high": 5}, "mode": "small"}))
  second = manager.inspect(question(mode="small", limits={"high": 5, "low": 1}))
  assert first["title"] == second["title"]
  assert first["action"] == "create"
  assert first["configuration"] == {"limits": {"low": 1, "high": 5}, "mode": "small"}
  assert first["title"] == default["title"] + ' : limits={"high":5,"low":1},mode="small"'
  assert manager.inspect(question(mode="large"))["title"] != first["title"]
  assert manager.inspect(question(mode="small", spacing="PAGE", topic="MISC"))["title"] == manager.inspect(question(mode="small"))["title"]
  assert manager.inspect(question(kwargs={"mode": "large"}, mode="small"))["title"] == manager.inspect(question(mode="small"))["title"]


def test_configured_bank_generates_with_requested_options(manager, monkeypatch):
  q = Quiz.from_exam_dicts([{
    "name": "Configured", "questions": {1: {"QLearning": {
      "class": "cst463.rl.q-learning", "num_steps": 5,
    }}},
  }])[0].questions[0]
  manager._banks = []
  title = manager.inspect(q)["title"]
  created = {**bank(), "title": title}
  manager._list = Mock(return_value=[created])
  export = Mock(return_value="configured.zip")
  monkeypatch.setattr("QuizGenerator.question_banks.export_qti_package", export)
  upload = Mock()
  monkeypatch.setattr("QuizGenerator.question_banks.upload_qti_package", upload)
  assert manager.ensure(q) == 10
  generated = export.call_args.args[0].questions[0]
  assert generated.registry_options["num_steps"] == 5
  # Two answers per step: verify the generated content uses five steps too.
  assert len(generated.instantiate(rng_seed=1).answers) == 10
  assert export.call_args.kwargs["bank_title"] == title
  assert upload.call_args.kwargs["settings"] == {"question_bank_name": title}
  assert manager.ensure(q) == 10
  upload.assert_called_once()


@pytest.mark.parametrize("value", [{1, 2}, float("nan"), float("inf"), {1: "integer key"}])
def test_unsupported_configuration_logs_fallback(manager, caplog, value):
  with caplog.at_level("INFO"):
    assert manager.ensure(question(setting=value)) is None
  assert "Inline upload for Evaluation" in caplog.text
  assert "configuration cannot be fingerprinted" in caplog.text
  manager.course._requester.request.assert_not_called()


def test_patchwork_and_groups_report_fallback(manager, caplog):
  from QuizGenerator.generation.question import QuestionGroup
  patchwork = Quiz.from_exam_dicts([{
    "name": "Patchwork", "questions": {1: {"Text": {"class": "FromText", "text": "hello"}}},
  }])[0].questions[0]
  group = QuestionGroup([question()], pick_once=False)
  with caplog.at_level("INFO"):
    assert manager.ensure(patchwork) is None
    assert manager.ensure(group) is None
  assert "patchwork questions" in caplog.text
  assert "YAML question groups" in caplog.text


@pytest.mark.parametrize("counts,action,count,additional", [
  ([], "create", 0, 100),
  ([100], "reuse", 100, 0),
  ([50], "grow", 50, 50),
  ([20, 30], "ambiguous", 0, 0),
  ([50, 110], "reuse", 110, 0),
])
def test_read_only_plan_matches_bank_capacity(manager, counts, action, count, additional):
  manager.course._requester.request.return_value.json.return_value = [
    bank(n, bank_id=i + 1) for i, n in enumerate(counts)
  ]
  row = manager.inspect(question())
  assert (row["action"], row["count"], row["additional"]) == (action, count, additional)
  manager.course.create_content_migration.assert_not_called()
  manager.course.create_quiz.assert_not_called()
  assert manager.course._requester.request.call_args.args[0] == "GET"


def test_yaml_status_does_not_prepare_or_upload(manager, monkeypatch):
  from QuizGenerator.question_banks import question_bank_status
  monkeypatch.setattr("QuizGenerator.question_banks.QuestionBanks", Mock(return_value=manager))
  monkeypatch.setattr(Quiz, "from_yaml", Mock(return_value=[Quiz("Status quiz", [question()], False)]))
  manager._list = Mock(return_value=[])
  manager.ensure = Mock(side_effect=AssertionError("status must not prepare banks"))
  rows = question_bank_status("quiz.yaml", manager.course)
  assert rows[0]["action"] == "create"
  assert rows[0]["quiz"] == "Status quiz"
  manager.ensure.assert_not_called()


def test_readable_configuration_names_are_sorted_and_unambiguous(manager):
  manager._banks = []
  row = manager.inspect(question(seq_len=2, causal_mask=False))
  assert row["title"] == bank()["title"] + " : causal_mask=false,seq_len=2"
  assert manager.inspect(question(seq_len="2"))["title"] != manager.inspect(question(seq_len=2))["title"]
  assert manager.inspect(question(mode="a,b=2"))["title"] != manager.inspect(question(mode="a", b=2))["title"]
  assert manager.inspect(question(**{"a=1,b": 2}))["title"] != manager.inspect(question(a=1, b=2))["title"]


def test_long_configuration_names_fall_back_without_canvas_calls(manager):
  plan = manager.inspect(question(description="x" * 300))
  assert plan["action"] == "inline"
  assert "255 characters" in plan["reason"]
  manager.course._requester.request.assert_not_called()


@pytest.mark.parametrize("count", [100, 125, 300])
def test_unpaginated_bank_listing_stops_without_next_link(manager, count, caplog):
  manager.course._requester.request.return_value.json.return_value = [bank(bank_id=i) for i in range(count)]
  with caplog.at_level("INFO"):
    assert len(manager._list()) == count
  manager.course._requester.request.assert_called_once()
  assert f"Finished listing {count} active question banks" in caplog.text


def test_small_pages_follow_server_next_link(manager):
  url = "https://canvas.example/api/v1/question_banks?context_type=Course&context_id=3&page=opaque"
  manager.course._requester.request.side_effect = [
    Mock(json=Mock(return_value=[bank(bank_id=1)]), links={"next": {"url": url}}),
    Mock(json=Mock(return_value=[bank(bank_id=2)]), links={}),
  ]
  assert [b["id"] for b in manager._list()] == [1, 2]
  assert manager.course._requester.request.call_args.args == ("GET",)
  assert manager.course._requester.request.call_args.kwargs == {"_url": url}


def test_repeated_page_fails_instead_of_looping(manager):
  response = Mock(json=Mock(return_value=[bank()]), links={"next": {"url": "?page=2"}})
  manager.course._requester.request.return_value = response
  with pytest.raises(QtiUploadError, match="without progress"):
    manager._list()
  assert manager.course._requester.request.call_count == 2


def test_repeated_next_link_fails_even_if_bank_ids_change(manager):
  manager.course._requester.request.side_effect = [
    Mock(json=Mock(return_value=[bank(bank_id=1)]), links={"next": {"url": "?page=2"}}),
    Mock(json=Mock(return_value=[bank(bank_id=2)]), links={"next": {"url": "?page=2"}}),
  ]
  with pytest.raises(QtiUploadError, match="next-page link"):
    manager._list()


def test_pagination_does_not_forward_credentials_to_another_host(manager):
  manager.course._requester.request.return_value.links = {"next": {"url": "https://other.example/api/v1/question_banks?page=2"}}
  manager.course._requester.request.return_value.json.return_value = [bank()]
  with pytest.raises(QtiUploadError, match="unexpected destination"):
    manager._list()
  manager.course._requester.request.assert_called_once()
