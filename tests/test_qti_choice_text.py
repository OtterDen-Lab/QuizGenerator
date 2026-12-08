"""Regression checks for literal choice text crossing XML and HTML boundaries."""
import zipfile
from types import SimpleNamespace

from lxml import etree, html

import QuizGenerator.generation.contentast as ca
from QuizGenerator.generation.quiz import Quiz
from QuizGenerator.qti_export import export_qti_package
from QuizGenerator.qti_export.adapter import adapt_instance
from QuizGenerator.qti_export.writer import _item


def test_choice_text_survives_xml_then_html_parsing():
  texts = ['<subject> <verb> <object> <modifier>',
           'shadows <object> through violently', '""', 'a & b < c',
           '&lt;object&gt;', '<img src="missing">']
  instance = SimpleNamespace(
    answers=[ca.Answer(text, kind=ca.Answer.CanvasAnswerKind.MULTIPLE_ANSWER,
                       correct=index == 2) for index, text in enumerate(texts)],
    body=ca.Paragraph(['Pick a string']), explanation=ca.Paragraph([]),
    value=1, can_be_numerical=False,
  )
  item = _item(adapt_instance(None, instance, title='Literal strings'), 1)
  # XML escaping alone is consumed when the QTI archive is read. The result
  # must still be safe when Canvas renders the imported answer as HTML.
  imported = etree.fromstring(etree.tostring(item))
  options = imported.findall('.//response_label/material/mattext')
  assert len(options) == len(texts)
  for option, expected in zip(options, texts):
    assert option.get('texttype') == 'text/html'
    rendered = html.fragment_fromstring(option.text, create_parent='div')
    assert rendered.text_content() == expected
    assert not rendered.xpath('.//object | .//img | .//subject | .//verb | .//modifier')


def test_language_bank_choices_preserve_nonterminals(tmp_path):
  quiz = Quiz.from_exam_dicts([{
    'name': 'Literal language bank',
    'questions': {1: {'Language': {'class': 'cst334.LanguageQuestion', 'kwargs': {
      'grammar_str_good': '<S> ::= | a | b',
      'grammar_str_bad': '<S> ::= | a | x',
    }}}},
  }])[0]
  package = export_qti_package(quiz, variations=1, base_seed=334,
                               output_path=tmp_path / 'language.zip', bank_only=True)
  with zipfile.ZipFile(package) as archive:
    path = next(n for n in archive.namelist() if n.endswith('.xml') and n != 'imsmanifest.xml')
    root = etree.fromstring(archive.read(path))
  options = root.xpath('//*[local-name()="response_label"]/*[local-name()="material"]/*[local-name()="mattext"]')
  rendered = [html.fragment_fromstring(option.text, create_parent='div').text_content()
              for option in options]
  assert set(rendered) == {'""', 'a', 'b', 'x', '<S>'}
  assert len(rendered) == len(set(rendered))
