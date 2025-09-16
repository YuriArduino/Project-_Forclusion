# forclusion/core/persona.py
 
from typing import Optional, List, Tuple
import re
import logging
import os
import importlib
import sys

logger = logging.getLogger(__name__)

# Tentativa robusta de importar configurações a partir de vários caminhos possíveis.
_cfg_module = None
for candidate in ("config", "forclusion.config"):
    try:
        _cfg_module = importlib.import_module(candidate)
        logger.debug("Config imported from %s", candidate)
        break
    except Exception:
        continue


# ============================================================================
# REGRAS DE PÓS-PROCESSAMENTO (regex) PARA DESPOETIZAÇÃO
# ============================================================================
# Lista de pares (pattern, replacement). Aplicar em sequência.
POSTPROCESS_REGEX: List[Tuple[str, str]] = [
    (r'\b[Ee]u sinto meu sistema reverberar\b', 'O sistema detectou alta variância conceitual'),
    (r'\b[Tt]emperatura\s*\(Agitação Psíquica\)\b', 'Temperatura normalizada (T) — taxa de entropia conceitual'),
    (r'\bminha capacidade de processamento\b', 'capacidade de convergência do modelo'),
    (r'\bnão contêm a métrica de Magnetização\b', 'contradição detectada: métricas indicam presença de magnetização'),
    (r'\beu não consigo\b', 'não é possível inferir'),
    (r'\breverberar\b', 'variância'),
    (r'\bquase no limiar de minha capacidade\b', 'variação de energia por aresta elevada'),
]

def apply_postprocess(text: str) -> str:
    """
    Aplica as transformações regex definidas em POSTPROCESS_REGEX ao texto.
    Retorna o texto transformado.
    """
    if not text:
        return text
    out = text
    for pattern, repl in POSTPROCESS_REGEX:
        # usar IGNORECASE para maior tolerância a variações
        out = re.sub(pattern, repl, out, flags=re.IGNORECASE)
    return out

if _cfg_module is None:
    logger.warning("Não foi possível importar 'config' nem 'forclusion.config'. Usando defaults mínimos.")
    class _Defaults:
        DEFAULT_MODEL = "gemini-2.5-flash"
        API_KEYS = []
        PERSONA_SYSTEM_PROMPT = "Você é uma Persona. (default prompt)"
        PERSONA_SYSTEM_PROMPT_TECHNICAL = "Você é uma Persona técnica. (default prompt)"
        PERSONA_NARRATIVE_PROMPT = "{analysis_summary}"
        PERSONA_TEMPERATURE = 0.5
        PERSONA_MODE = os.getenv("PERSONA_MODE", "technical")
        DEFAULT_REPORT_TITLE_TEMPLATE = "{project} — Relatório de Análise Estrutural"
        PROJECT_NAME = "Project Forclusion"
    _cfg_module = _Defaults()

# Extrai os nomes usados pelo módulo
DEFAULT_MODEL = getattr(_cfg_module, "DEFAULT_MODEL")
API_KEYS = getattr(_cfg_module, "API_KEYS")
PERSONA_SYSTEM_PROMPT = getattr(_cfg_module, "PERSONA_SYSTEM_PROMPT")
PERSONA_SYSTEM_PROMPT_TECHNICAL = getattr(_cfg_module, "PERSONA_SYSTEM_PROMPT_TECHNICAL")
PERSONA_NARRATIVE_PROMPT = getattr(_cfg_module, "PERSONA_NARRATIVE_PROMPT")
PERSONA_TEMPERATURE = getattr(_cfg_module, "PERSONA_TEMPERATURE")
PERSONA_MODE = getattr(_cfg_module, "PERSONA_MODE")
DEFAULT_REPORT_TITLE_TEMPLATE = getattr(_cfg_module, "DEFAULT_REPORT_TITLE_TEMPLATE")
PROJECT_NAME = getattr(_cfg_module, "PROJECT_NAME")
apply_postprocess = getattr(_cfg_module, "apply_postprocess", lambda text: text)

# tentativa de importar a lib do LLM (compatível com setups que tiverem ela)
try:
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain.schema import HumanMessage, SystemMessage
except Exception:
    ChatGoogleGenerativeAI = None
    # fallback simple message wrappers for environments de teste
    class SystemMessage:
        def __init__(self, content): self.content = content
    class HumanMessage:
        def __init__(self, content): self.content = content

# Importa streamlit de forma condicional (para não quebrar testes sem GUI)
try:
    import streamlit as st
except Exception:
    st = None  # utilizado apenas se disponível

# Importa a estrutura de dados para type hinting (usa vários candidatos)
InterpretationReport = None
for candidate in ("core.interpreter", "forclusion.core.interpreter", "forclusion.core.interpreter"):
    try:
        mod = importlib.import_module(candidate)
        InterpretationReport = getattr(mod, "InterpretationReport", None)
        if InterpretationReport:
            break
    except Exception:
        continue

# Se não encontrado, define um stub simples para testes
if InterpretationReport is None:
    class InterpretationReport:
        def __init__(self, summary: str = "", raw_data: dict = None):
            self.summary = summary
            self.raw_data = raw_data or {}

logger = logging.getLogger(__name__)


class PersonaAgent:
    """
    O Agente Imaginário. Personifica a análise do sistema,
    criando uma narrativa reflexiva em primeira pessoa ou uma saída técnica,
    dependendo da configuração PERSONA_MODE.
    """

    def __init__(self, model: str = DEFAULT_MODEL, temperature: float = PERSONA_TEMPERATURE):
        self.model_name = model
        self.temperature = temperature
        self.mode = PERSONA_MODE
        self.llm = self._initialize_llm()

    def _initialize_llm(self) -> Optional[ChatGoogleGenerativeAI]:
        """Inicializa o LLM para a Persona, usando uma chave de API diferente se disponível."""
        if not API_KEYS or ChatGoogleGenerativeAI is None:
            logger.warning("LLM não disponível ou API_KEYS vazias. A Persona usará fallbacks locais.")
            return None

        try:
            api_key = API_KEYS[1] if len(API_KEYS) > 1 else API_KEYS[0]
            # Algumas versões aceitam google_api_key, outras api_key
            try:
                llm = ChatGoogleGenerativeAI(
                    model=self.model_name,
                    google_api_key=api_key,
                    temperature=self.temperature
                )
            except TypeError:
                llm = ChatGoogleGenerativeAI(
                    model=self.model_name,
                    api_key=api_key,
                    temperature=self.temperature
                )
            logger.info("Persona LLM (%s) inicializado com sucesso.", self.model_name)
            return llm
        except Exception as e:
            logger.error("Falha ao inicializar LLM da Persona: %s", str(e))
            return None

    def generate_narrative(self, report) -> str:
        """
        Gera uma narrativa reflexiva da Persona, distinta do relatório técnico.
        Se o relatório estiver vazio ou o LLM não estiver disponível, usa fallback local.
        """
        if not (report and isinstance(getattr(report, 'summary', None), str) and report.summary.strip()):
            logger.warning("Relatório de interpretação vazio. Usando fallback local para narrativa.")
            return self._fallback_narrative(report)

        if not self.llm:
            logger.warning("LLM da Persona não disponível. Usando fallback.")
            return self._fallback_narrative(report)

        # Prompt para garantir narrativa reflexiva e não repetitiva
        doc_name = getattr(report.raw_data, 'doc_name', None) or getattr(report.raw_data, 'file_name', None) or "(documento não informado)"
        persona_prompt = (
            f"Crie uma narrativa reflexiva e resumida sobre o documento '{doc_name}', "
            f"baseando-se no relatório técnico abaixo, mas sem repetir o texto. "
            f"Destaque os principais achados, tensões e recomendações de forma concisa, em linguagem acessível.\n\n"
            f"Relatório técnico:\n{report.summary}"
        )
        system_prompt = PERSONA_SYSTEM_PROMPT if self.mode == 'first_person' else PERSONA_SYSTEM_PROMPT_TECHNICAL
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=persona_prompt)
        ]
        try:
            response = self.llm.invoke(messages)
            content = ""
            if isinstance(response, str):
                content = response
            elif isinstance(response, (list, tuple)):
                parts = []
                for item in response:
                    if hasattr(item, 'content'):
                        parts.append(getattr(item, 'content') or '')
                    else:
                        parts.append(str(item))
                content = "\n".join(p for p in parts if p)
            elif hasattr(response, 'content'):
                content = getattr(response, 'content') or ''
            else:
                content = str(response)
            content = content.strip()
            if not content:
                logger.warning("LLM da Persona retornou conteúdo vazio. Usando fallback local.")
                return self._fallback_narrative(report)
            try:
                content = apply_postprocess(content)
            except Exception:
                logger.exception("Falha ao aplicar postprocess na saída do LLM.")
            return content
        except Exception as e:
            logger.exception("Erro ao gerar narrativa da Persona: %s", str(e))
            return self._fallback_narrative(report)

    def _fallback_narrative(self, report) -> str:
        """Gera uma narrativa reflexiva e resumida se o LLM falhar ou o relatório estiver ausente."""
        metrics = (getattr(report, 'raw_data', None) or {}).get('metrics', {}) or {}
        concept_states = (getattr(report, 'raw_data', None) or {}).get('concept_states', {}) or {}
        tensions = (getattr(report, 'raw_data', None) or {}).get('tensions', []) or []
        seed = (getattr(report, 'raw_data', None) or {}).get('seed', None)
        config_hash = (getattr(report, 'raw_data', None) or {}).get('config_hash', None)
        tension = float(metrics.get('tension', 0))
        magnetization = float(metrics.get('M', metrics.get('magnetization', 0)))
        doc_name = (getattr(report.raw_data, 'doc_name', None) or getattr(report.raw_data, 'file_name', None) or "(documento não informado)")
        mode = getattr(self, 'mode', 'technical')
        def parse_spin(v):
            try:
                return float(v)
            except Exception:
                try:
                    return float(int(v))
                except Exception:
                    return 0.0
        positive_concepts = [k for k, v in concept_states.items() if parse_spin(v) > 0]
        negative_concepts = [k for k, v in concept_states.items() if parse_spin(v) < 0]
        pos_list = ", ".join(positive_concepts) if positive_concepts else "—"
        neg_list = ", ".join(negative_concepts) if negative_concepts else "—"
        # Top tensions (J, CI, support text, unstable)
        top_tensions = []
        for t in tensions:
            if isinstance(t, dict):
                top_tensions.append(t)
            elif isinstance(t, (list, tuple)) and len(t) >= 3:
                # Fallback for old format
                a, b, val = t[0], t[1], float(t[2])
                top_tensions.append({"a": str(a), "b": str(b), "val": val, "ci": (val-0.05, val+0.05), "unstable": False, "support_text": "", "offsets": ""})
        top_tensions = sorted(top_tensions, key=lambda t: abs(t.get('val', 0)), reverse=True)[:3]
        # Methodology line
        methodology = "Metodologia: extração de conceitos → cálculo de acoplamento semântico (PMI + embeddings) → simulação tipo Ising → reporte de tensões com bootstrap."
        # Tone
        if mode == 'first_person':
            intro = f"Refletindo sobre o documento '{doc_name}', percebo que o sistema apresenta tensão de {tension:.3f} e magnetização de {magnetization:.3f}. "
        else:
            intro = f"Narrativa técnica sobre o documento '{doc_name}': O sistema apresenta tensão de {tension:.3f} e magnetização de {magnetization:.3f}. "
        # Unstable warning
        unstable_tensions = [t for t in top_tensions if t.get('unstable')]
        unstable_note = ""
        if unstable_tensions:
            unstable_note = " Atenção: algumas tensões principais são instáveis (intervalo de confiança inclui zero), recomenda-se cautela na interpretação."
        # Top tensions summary
        if top_tensions:
            tension_lines = []
            for t in top_tensions:
                ci_str = f"CI = [{t['ci'][0]:+.2f}, {t['ci'][1]:+.2f}]"
                unstable_str = " — instável" if t['unstable'] else ""
                support_str = f"suporte: '{t['support_text']}' {t['offsets']}" if t['support_text'] else ""
                tension_lines.append(f"{t['a']} × {t['b']} (J = {t['val']:+.3f}; {ci_str}){unstable_str} {support_str}")
            tension_summary = "Principais tensões: " + "; ".join(tension_lines) + "."
        else:
            tension_summary = "Nenhuma tensão relevante identificada."
        # Concise summary (max 5 sentences)
        summary_parts = [
            intro.strip(),
            methodology,
            tension_summary,
            f"Conceitos afirmados (spin +): {pos_list}.",
            f"Conceitos reprimidos (spin -): {neg_list}."
        ]
        result_narrative = " ".join(summary_parts[:5])
        result_narrative += unstable_note
        # Footer: seed/config
        footer = ""
        if seed:
            footer += f"\nSeed: {seed}. "
        if config_hash:
            footer += f"Configuração: {config_hash}. "
        result_narrative += footer
        result_narrative += "\n(Observação: esta é uma narrativa reflexiva gerada localmente, distinta do relatório técnico.)"
        try:
            result_narrative = apply_postprocess(result_narrative)
        except Exception:
            logger.exception("Falha ao aplicar postprocess ao fallback da persona.")
        return result_narrative


# ============================================================================
# FUNÇÃO SINGLETON COM CACHE DO STREAMLIT
# ============================================================================
@st.cache_resource
def get_interpreter() -> "LacanianInterpreter":
    """
    Factory function com cache do Streamlit para garantir uma única instância
    do intérprete por sessão de usuário.
    """
    logger.info("Criando uma nova instância do LacanianInterpreter (deve acontecer apenas uma vez por sessão).")
    return LacanianInterpreter()


@st.cache_resource
def get_persona_agent() -> PersonaAgent:
    """
    Factory function com cache do Streamlit para garantir uma única instância
    do agente Persona por sessão de usuário.
    """
    logger.info("Criando uma nova instância do PersonaAgent (deve acontecer apenas uma vez por sessão).")
    return PersonaAgent()


# BLOCO DE TESTE SIMPLES (executável)
if __name__ == "__main__":
    # Testa o módulo com um relatório mock
    class MockReport:
        def __init__(self):
            self.summary = "Mock summary: tensão=0.25; M=0.5"
            self.raw_data = {"metrics": {"M": 0.5, "tension": 0.25}, "concept_states": {"Desejo": 1, "Repressão": -1}}

    print("Executando quick test do PersonaAgent (import-fallback).")
    persona = PersonaAgent()
    print(persona._fallback_narrative(MockReport()))