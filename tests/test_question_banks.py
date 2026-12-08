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
  return QuestionBanks(Mock(id=3))


def test_default_identity_and_customization():
  default = question(topic="MISC", spacing="PAGE")
  assert bank_class_name(default) == "functionevaluation"
  assert bank_class_name(question(kwargs={"max_value": 5})) is None
  assert bank_class_name(question(max_value=5)) is None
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
    Mock(json=Mock(return_value=first_page)),
    Mock(json=Mock(return_value=[bank(bank_id=101)])),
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
