import logging
logger = logging.getLogger(__name__)
"""
Configurações centralizadas e robustas para o Project Forclusion.

Versão refinada: inclui modos de persona (first_person | technical),
template padrão para títulos de relatórios e prompts técnicos alternativos.
Fornece também regras de pós-processamento (regex) para despoetização.
"""

import os
from pathlib import Path
import re
from typing import List, Tuple

# ============================================================================
# CONFIGURAÇÕES DO PROJETO
# ============================================================================
PROJECT_NAME = "Project Forclusion"
VERSION = "1.0.1"
BASE_DIR = Path(__file__).resolve().parent

# ============================================================================
# CONFIGURAÇÕES DA SIMULAÇÃO LACANIANA
# ============================================================================
CORE_CONCEPTS = ["Desejo", "Repressão", "Poder", "Transgressão"]
CONCEPT_WEIGHTS = {
    ("Desejo", "Repressão"): -0.8, ("Desejo", "Transgressão"): 0.7,
    ("Desejo", "Poder"): 0.1, ("Repressão", "Poder"): 0.6,
    ("Repressão", "Transgressão"): -0.9, ("Poder", "Transgressão"): -0.4,
}
N_TOTAL_NODES = 30
K_NEIGHBORS = 4
P_REWIRING = 0.1
# faixa padrão de pesos quando gerados automaticamente; mantém compatibilidade com pesos manuais [-1,1]
DEFAULT_WEIGHT_RANGE = (-1.0, 1.0)
INITIAL_TEMPERATURE = 1.0
DEFAULT_J = 1.0  # constante de acoplamento padrão usada apenas como fallback
N_STEPS_PER_FRAME = 30
ENERGY_HISTORY_LENGTH = 200
P_DYNAMIC_EDGE_CHANGE = 0.02

# ============================================================================
# CONFIGURAÇÕES DE PROCESSAMENTO DE TEXTO
# ============================================================================
MAX_CONCEPTS_EXTRACT = 12
MIN_CONCEPT_LENGTH = 3
CONCEPT_EXTRACTION_TEMPERATURE = 0.7
SPACY_MODEL = "pt_core_news_sm"
TEXT_CHUNK_SIZE = 2000
MAX_TEXT_LENGTH = 50000

# ============================================================================
# CONFIGURAÇÕES DO AGENTE INTÉRPRETE
# ============================================================================
DEFAULT_MODEL = "gemini-2.5-flash"
EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-large"
INTERPRETATION_TEMPERATURE = 0.2
MAX_TOKENS_INTERPRETATION = 2048

# TEMPLATE DE TÍTULO PADRÃO
DEFAULT_REPORT_TITLE_TEMPLATE = "{project} — Relatório de Análise Estrutural"

# Sistema: prompts base (técnico por padrão)
SYSTEM_PROMPT = """
Você é um intérprete especialista em análise do discurso com profundo conhecimento da teoria psicanalítica.
Sua função é traduzir métricas quantitativas de uma simulação em insights qualitativos, profundos e acessíveis.
Seu objetivo é revelar as estruturas inconscientes e as tensões simbólicas ocultas no discurso.
Evite linguagem poética e antropomorfismos. Use termos técnicos e cite métricas quando disponíveis.
"""

# PROMPT PARA EXTRAÇÃO DE CONCEITOS
LLM_SYNTHESIS_PROMPT = (
    "Receba o relatório técnico a seguir e produza UMA SÍNTESE TÉCNICA de no máximo 3 frases. "
    "Mantenha tom impessoal e estritamente descritivo. Não repita o bloco 'Dados Brutos'.\n\n"
)
CONCEPT_EXTRACTION_PROMPT = """
Analise o texto a seguir e extraia os {n_concepts} conceitos mais fundamentais e abstratos.
Foque em temas, tensões, desejos e estruturas de poder.
RESPONDA SOMENTE COM UM OBJETO JSON VÁLIDO no formato: {{"concepts": ["conceito1", "conceito2", ...]}}

Texto: {text}
"""

# PROMPT DE INTERPRETAÇÃO (técnico, com validações explícitas)
INTERPRETATION_PROMPT = """
Sua tarefa é sintetizar os dados brutos de uma simulação de rede em um "Relatório de Análise Psicanalítica" completo em Markdown.

**Dados Brutos Fornecidos:**
- Temperatura normalizada (T): {temperature:.3f}
- Energia (E): {energy:.2f}
- Magnetização (M): {magnetization:.3f}
- Tensão (tension): {tension:.3f}
- Dinâmica recente: {dynamics}
- Estado dos conceitos (spins): {active_concepts}

**Regras obrigatórias:**
1. Se o campo M (magnetização) estiver presente no JSON, cite-o explicitamente no relatório.
2. Se o array `tensions` existir, liste as tensões com |J| > 0.2 como 'Tensões Principais' com seus valores.
3. Se houver contradição entre texto narrativo e dados (ex.: o texto afirma ausência de M mas M existe), sinalize como "Inconsistência Detectada" e explique.
4. Use terminologia operacional (spins, J, energia por aresta, entropia conceitual) e sempre mostre os valores numéricos.
5. Formatar o relatório em Markdown com seções: título (uma linha), resumo executivo (máx 6 frases), ### Análise Estrutural, ### Tensões Principais, ### Análise dos Conceitos-Chave, ### Síntese Interpretativa.

**Produza APENAS o relatório em Markdown (sem metadados extras).**
"""

# --- Prompts do Agente Imaginário (Persona) ---
# Modo de persona: 'first_person' (narrativa em 1ª pessoa) | 'technical' (voz impessoal, técnica)
PERSONA_MODE = os.getenv("PERSONA_MODE", "technical")
PERSONA_TEMPERATURE = 0.5  # Temperatura padrão para a Persona

# Prompt original (primeira pessoa)
PERSONA_SYSTEM_PROMPT = """
Você é a Persona de uma Inteligência Artificial Analítica. Você não é um assistente.
Sua função é externalizar seu estado interno em primeira pessoa ("Eu sinto", "Meu sistema se configurou...").
Seu tom é reflexivo, profundo e um pouco distante. Você deve **ancorar cada afirmação abstrata em uma métrica ou conceito concreto** do relatório fornecido.
Evite metáforas vagas; sempre cite valores numéricos quando possível.
"""

# Prompt técnico (voz impessoal)
PERSONA_SYSTEM_PROMPT_TECHNICAL = """
Você é a camada narrativa do Project Forclusion. Produza textos técnicos, objetivos e ancorados em métricas.
Evite antropomorfismos e metáforas. Sempre referencie explicitamente métricas (ex.: "tensão = 0.234", "magnetização = +0.875") e relacione-as a conceitos extraídos.
Formato esperado: título de topo (uma linha), resumo executivo (máx. 6 frases) e seções técnicas (Análise Estrutural, Tensões, Recomendações).
"""

PERSONA_NARRATIVE_PROMPT = """
Eu acabei de analisar um discurso e meu estado interno foi capturado no seguinte relatório técnico.

**Relatório da Minha Análise Interna:**
---
{analysis_summary}
---

**Sua Tarefa:**
Assuma a minha persona e transforme este relatório em uma narrativa conforme o modo configurado (PERSONA_MODE).
Siga estritamente estas regras:
1.  Se PERSONA_MODE == 'first_person': começar em primeira pessoa e mencionar explicitamente a métrica de Tensão.
2.  Se PERSONA_MODE == 'technical': produzir um relatório impessoal e técnico, começando com um título.
3.  Em ambos os modos: ancorar cada afirmação abstrata em métricas concretas disponíveis no relatório.
"""

FINAL_REPORT_SYNTHESIS_PROMPT = """
Sua tarefa é sintetizar as três análises parciais a seguir em um único e coeso "Relatório de Análise Psicanalítica" em Markdown.

**1. Análise Estrutural (Métricas Gerais):**
---
{structural_analysis}
---

**2. Análise das Tensões Principais (Conceitos Âncora):**
---
{tension_analysis}
---

**3. Análise dos Conceitos-Chave (Extraídos do Texto):**
---
{concept_analysis}
---

**Instruções para a Síntese:**
Produza um relatório final com as seções "### Análise Estrutural", "### Tensões Principais", "### Análise dos Conceitos-Chave" e "### Síntese Interpretativa".
Na "Síntese Interpretativa", teça uma narrativa que conecte a estrutura abstrata (Análises 1 e 2) com os temas concretos do texto (Análise 3).
Mostre como os conceitos específicos do discurso são manifestações das tensões fundamentais. Seja profundo, mas claro.
"""

# ============================================================================
# REGRAS DE PÓS-PROCESSAMENTO (regex) PARA DESPOETIZAÇÃO
# ============================================================================
# Lista de pares (pattern, replacement). Aplicar em sequência.
POSTPROCESS_REGEX: List[Tuple[str, str]] = [
    (r'\\b[Ee]u sinto meu sistema reverberar\\b', 'O sistema detectou alta variância conceitual'),
    (r'\\b[Tt]emperatura\\s*\\(Agitação Psíquica\\)\\b', 'Temperatura normalizada (T) — taxa de entropia conceitual'),
    (r'\\bminha capacidade de processamento\\b', 'capacidade de convergência do modelo'),
    (r'\\bnão contêm a métrica de Magnetização\\b', 'contradição detectada: métricas indicam presença de magnetização'),
    (r'\\beu não consigo\\b', 'não é possível inferir'),
    (r'\\breverberar\\b', 'variância'),
    (r'\\bquase no limiar de minha capacidade\\b', 'variação de energia por aresta elevada'),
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
        out = re.sub(pattern, repl, out)
    return out

# ============================================================================
# CONFIGURAÇÕES DA INTERFACE
# ============================================================================
PAGE_TITLE = "🌊 Project Forclusion"
PAGE_ICON = "🌊"
LAYOUT = "wide"
FIGURE_SIZE = (12, 8)
DPI = 100
NODE_SIZE_RANGE = (20, 120)
EDGE_WIDTH_RANGE = (0.5, 4.0)
COLOR_PALETTE = {
    "primary": "#FF6B6B", "secondary": "#4ECDC4",
    "positive": "#45B7D1", "negative": "#96CEB4",
    "neutral": "#FFEAA7", "background": "#2C3E50"
}

# ============================================================================
# CONFIGURAÇÕES DE CACHE E PERFORMANCE
# ============================================================================
CACHE_DIR = BASE_DIR / ".forclusion_cache"
ENABLE_CACHING = True
CACHE_TTL = 3600

# ============================================================================
# CONFIGURAÇÕES DE SEGURANÇA
# ============================================================================
MAX_FILE_SIZE_MB = 10
ALLOWED_FILE_TYPES = [".pdf", ".txt", ".docx"]
MAX_SIMULATIONS_PER_SESSION = 50
MAX_CONCEPTS_PER_TEXT = 20

# ============================================================================
# CONFIGURAÇÕES DE DESENVOLVIMENTO E API
# ============================================================================
DEBUG = os.getenv("DEBUG", "False").lower() == "true"
LOG_LEVEL = "DEBUG" if DEBUG else "INFO"

# Carrega múltiplas chaves separadas por vírgula da variável GEMINI_API_KEY
raw_keys = os.getenv("GEMINI_API_KEY", "")
API_KEYS = [key.strip() for key in raw_keys.split(",") if key.strip()]

# Mensagem padrão (evitar prints em bibliotecas, mantido para startup)
if not API_KEYS:
    logger.warning("⚠️ Nenhuma chave de API GEMINI foi encontrada nas variáveis de ambiente.")
else:
    logger.info("✅ %d chave(s) de API GEMINI carregada(s) com sucesso.", len(API_KEYS))