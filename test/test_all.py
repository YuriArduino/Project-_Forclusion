import re
import pytest
import numpy as np
from core.text_processor import TextProcessor
from core.simulation import LacanianEthicalNetwork
from core.persona import PersonaAgent
from core.interpreter import LacanianInterpreter


# -----------------------------
# Helpers
# -----------------------------
class MockUploadedFile:
    def __init__(self, name, content):
        self._name = name
        self._content = content
    @property
    def name(self): return self._name
    def getvalue(self): return self._content

def make_report(summary: str = "", metrics: dict = None, concept_states: dict = None):
    class MockReport:
        def __init__(self, summary, metrics, concept_states):
            self.summary = summary
            self.raw_data = {
                "metrics": metrics or {"M": 0.0, "E": 0.0, "tension": 0.123, "temperature": 1.0},
                "concept_states": concept_states or {"Desejo": -1, "Repressão": 1}
            }
    return MockReport(summary, metrics, concept_states)


# -----------------------------
# TextProcessor Tests
# -----------------------------
def test_process_files():
    processor = TextProcessor()
    sample_text = "Desejo e repressão."
    mock_file = MockUploadedFile("test.txt", sample_text.encode('utf-8'))
    result_text = processor.process_files([mock_file])
    assert sample_text in result_text

def test_extract_concepts_with_llm(mocker):
    processor = TextProcessor()
    mock_response = type('obj', (), {'content': '{"concepts": ["Desejo","Repressão","Estrutura"]}'})()
    mock_llm = mocker.Mock()
    mock_llm.invoke.return_value = mock_response
    mocker.patch('core.text_processor.TextProcessor._initialize_llm', return_value=mock_llm)

    concepts = processor.extract_concepts_with_llm("texto de teste")
    assert isinstance(concepts, list)
    assert "Desejo" in concepts and "Repressão" in concepts

def test_extract_concepts_without_llm(mocker):
    mocker.patch('core.text_processor.TextProcessor._initialize_llm', return_value=None)
    processor = TextProcessor()
    concepts = processor.extract_concepts_with_llm("qualquer texto")
    assert concepts == []


# -----------------------------
# Simulation Tests
# -----------------------------
MOCK_TEXT = "Desejo e repressão criam poder e transgressão."
MOCK_CONCEPTS = ["Desejo", "Repressão", "Poder", "Transgressão"]

def test_simulation_initialization():
    sim = LacanianEthicalNetwork(text_content=MOCK_TEXT, concepts=MOCK_CONCEPTS, seed=42)
    assert sim.n_nodes >= 2
    assert all(c in sim.all_concepts for c in MOCK_CONCEPTS)

def test_run_simulation_frame():
    sim = LacanianEthicalNetwork(text_content=MOCK_TEXT, concepts=MOCK_CONCEPTS, seed=42)
    initial_steps = sim.step_count
    for _ in range(3):
        sim.run_simulation_frame()
    assert sim.step_count > initial_steps

def test_save_and_load_state(tmp_path):
    filepath = tmp_path / "state.json"
    sim_original = LacanianEthicalNetwork(text_content=MOCK_TEXT, concepts=MOCK_CONCEPTS, seed=123)
    sim_original.save_state(str(filepath))
    sim_loaded = LacanianEthicalNetwork.load_state(str(filepath))
    assert np.array_equal(sim_original.spins, sim_loaded.spins)


# -----------------------------
# PersonaAgent Tests
# -----------------------------
def test_persona_with_mocked_llm_returns_llm_content(mocker):
    mock_response = type("obj", (), {"content": "Eu, como Persona, percebo alta tensão."})()
    mock_llm = mocker.Mock()
    mock_llm.invoke.return_value = mock_response
    mocker.patch("core.persona.PersonaAgent._initialize_llm", return_value=mock_llm)

    persona = PersonaAgent()
    report = make_report(summary="Resumo breve")
    narrative = persona.generate_narrative(report)

    assert isinstance(narrative, str)
    assert "tensão" in narrative.lower()

def test_persona_fallback_on_empty_summary_even_with_llm(mocker):
    mock_llm = mocker.Mock()
    mocker.patch("core.persona.PersonaAgent._initialize_llm", return_value=mock_llm)

    persona = PersonaAgent()
    report = make_report(summary="", metrics={"M": -0.15, "E": 10.0, "tension": 0.75})
    narrative = persona.generate_narrative(report)

    assert isinstance(narrative, str)
    assert re.search(r"(tensão|configurou|Resumo Executivo)", narrative, re.I)

def test_persona_handles_empty_llm_response_and_uses_fallback(mocker):
    empty_response = type("obj", (), {"content": ""})()
    mock_llm = mocker.Mock()
    mock_llm.invoke.return_value = empty_response
    mocker.patch("core.persona.PersonaAgent._initialize_llm", return_value=mock_llm)

    persona = PersonaAgent()
    report = make_report(summary="Relatório presente, mas LLM vazio.")
    narrative = persona.generate_narrative(report)

    assert isinstance(narrative, str)
    assert "fallback" in narrative.lower() or "observação" in narrative.lower()

def test_persona_without_llm_uses_local_fallback(mocker):
    mocker.patch("core.persona.PersonaAgent._initialize_llm", return_value=None)

    persona = PersonaAgent()
    report = make_report(summary="Relatório sem LLM.",
                         metrics={"M": 0.05, "E": 5.5, "tension": 0.10},
                         concept_states={"Poder": 1, "Transgressão": -1})
    narrative = persona.generate_narrative(report)

    assert isinstance(narrative, str)
    assert "Poder" in narrative or "Transgressão" in narrative


# -----------------------------
# Interpreter Tests
# -----------------------------
def test_interpretation_fallback_without_llm(mocker):
    mocker.patch('core.interpreter.LacanianInterpreter._initialize_llm', return_value=None)
    interpreter = LacanianInterpreter()
    sim = LacanianEthicalNetwork(text_content=MOCK_TEXT, concepts=MOCK_CONCEPTS, seed=42)
    report = interpreter.interpret_simulation(sim.snapshot())
    assert re.search(r"(Resumo Executivo|Relatório Técnico)", report.summary)

def test_interpretation_with_mocked_llm(mocker):
    mock_response = mocker.Mock()
    mock_response.content = "Análise mockada com Tensão e Estrutura."
    mock_llm = mocker.Mock()
    mock_llm.invoke.return_value = mock_response
    mocker.patch('core.interpreter.LacanianInterpreter._initialize_llm', return_value=mock_llm)

    interpreter = LacanianInterpreter()
    sim = LacanianEthicalNetwork(text_content=MOCK_TEXT, concepts=MOCK_CONCEPTS, seed=42)
    report = interpreter.interpret_simulation(sim.snapshot())
    assert "Análise mockada" in report.summary
    # Garante que CI e suporte textual são gerados ao menos como placeholders
    assert "CI" in report.summary and "suporte" in report.summary


# -----------------------------
# Consistência entre concept_states e summary
# -----------------------------
def test_concept_states_consistency_in_summary(mocker):
    mocker.patch('core.interpreter.LacanianInterpreter._initialize_llm', return_value=None)
    interpreter = LacanianInterpreter()
    concepts = ["Desejo", "Repressão", "Poder", "Transgressão"]
    sim = LacanianEthicalNetwork(text_content="Desejo e repressão criam poder e transgressão.",
                                 concepts=concepts, seed=123)
    report = interpreter.interpret_simulation(sim.snapshot())

    # Verifica que todos os conceitos aparecem no resumo textual
    summary_lower = report.summary.lower()
    for concept in report.raw_data.get("concept_states", {}):
        assert concept.lower() in summary_lower, f"Conceito '{concept}' ausente no resumo"
