# forclusion/core/text_processor.py

"""
Processador de Texto para Extração de Conceitos.
Converte documentos brutos (PDF, TXT) em uma lista estruturada de conceitos
para alimentar o motor de simulação.
"""

import io
import re
import json
import spacy
from typing import List, Dict, Optional, Any
import fitz  # PyMuPDF
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema import HumanMessage, SystemMessage
import logging

# Importa as configurações centralizadas
from config import (
    MAX_CONCEPTS_EXTRACT, CONCEPT_EXTRACTION_TEMPERATURE, SPACY_MODEL,
    MAX_TEXT_LENGTH, API_KEYS, CONCEPT_EXTRACTION_PROMPT, SYSTEM_PROMPT,
    DEFAULT_MODEL, MIN_CONCEPT_LENGTH
)

# Configuração do logger para este módulo
logger = logging.getLogger(__name__)

class TextProcessor:
    """
    Orquestra a leitura de arquivos, extração de texto e análise conceitual
    usando SpaCy e um Large Language Model (LLM).
    """
    def __init__(self):
        self._nlp = None
        self._llm = None
        self._key_iterator = iter(API_KEYS) # Iterador para rodízio de chaves

    @property
    def nlp(self):
        """Lazy loader para o modelo SpaCy."""
        if self._nlp is None:
            try:
                self._nlp = spacy.load(SPACY_MODEL)
                logger.info(f"Modelo SpaCy '{SPACY_MODEL}' carregado com sucesso.")
            except OSError:
                logger.error(f"Modelo SpaCy '{SPACY_MODEL}' não encontrado. Por favor, instale com: python -m spacy download {SPACY_MODEL}")
                # Retorna um objeto nulo para evitar erros, mas as funcionalidades dependentes não funcionarão
                return None
        return self._nlp

    @property
    def llm(self):
        """Lazy loader para o modelo LLM, com rodízio de API keys."""
        if self._llm is None:
            self._llm = self._initialize_llm()
        return self._llm

    def _initialize_llm(self):
        """Inicializa e retorna uma instância do LLM, usado para facilitar testes com mock."""
        if not API_KEYS:
            logger.warning("Nenhuma chave de API da Gemini encontrada. Funções de LLM estarão desabilitadas.")
            return None
        try:
            api_key = next(self._key_iterator, API_KEYS[0])
            llm_instance = ChatGoogleGenerativeAI(
                model=DEFAULT_MODEL,
                google_api_key=api_key,
                temperature=CONCEPT_EXTRACTION_TEMPERATURE
            )
            logger.info(f"LLM ({DEFAULT_MODEL}) inicializado com sucesso.")
            return llm_instance
        except Exception as e:
            logger.error(f"Falha ao inicializar o LLM: {e}")
            return None
        
    def process_files(self, uploaded_files: List[Any]) -> str:
        """
        Processa uma lista de arquivos do Streamlit, extrai e combina o texto.
        
        Args:
            uploaded_files: Lista de objetos UploadedFile do Streamlit.
            
        Returns:
            Uma única string com todo o texto combinado.
        """
        full_text = []
        for file in uploaded_files:
            content = file.getvalue()
            filename = file.name.lower()
            
            if filename.endswith(".pdf"):
                text = self._extract_text_from_pdf(content)
                full_text.append(text)
            elif filename.endswith(".txt"):
                text = self._extract_text_from_txt(content)
                full_text.append(text)
            else:
                logger.warning(f"Tipo de arquivo não suportado: {file.name}. Ignorando.")
        
        combined_text = "\n\n--- FIM DO DOCUMENTO ---\n\n".join(full_text)
        
        if len(combined_text) > MAX_TEXT_LENGTH:
            logger.warning(f"Texto combinado truncado para {MAX_TEXT_LENGTH} caracteres.")
            return combined_text[:MAX_TEXT_LENGTH]
        
        return combined_text

    def _extract_text_from_pdf(self, file_content: bytes) -> str:
        """Método privado para extrair texto de um único PDF."""
        try:
            doc = fitz.open(stream=file_content, filetype="pdf")
            text = "".join(page.get_text() for page in doc)
            doc.close()
            return text
        except Exception as e:
            logger.error(f"Erro ao extrair texto do PDF: {e}")
            return "" # Retorna string vazia em caso de erro

    def _extract_text_from_txt(self, file_content: bytes) -> str:
        """Método privado para extrair texto de um único TXT com fallback de encoding."""
        for encoding in ['utf-8', 'latin-1', 'cp1252']:
            try:
                return file_content.decode(encoding)
            except UnicodeDecodeError:
                continue
        logger.warning("Não foi possível decodificar o arquivo TXT com os encodings comuns.")
        return "" # Retorna string vazia se todos os encodings falharem

    def extract_concepts_with_llm(self, text: str, num_concepts: int = MAX_CONCEPTS_EXTRACT) -> List[str]:
        """
        Usa o LLM para extrair os conceitos fundamentais de um texto.
        
        Args:
            text: O texto completo a ser analisado.
            num_concepts: O número de conceitos a extrair.
            
        Returns:
            Uma lista de strings, onde cada string é um conceito.
        """
        if not self.llm:
            logger.error("LLM não está disponível. Não é possível extrair conceitos.")
            return []
        if not text.strip():
            logger.warning("Texto de entrada está vazio. Nenhum conceito a extrair.")
            return []

        prompt = CONCEPT_EXTRACTION_PROMPT.format(n_concepts=num_concepts, text=text[:4000]) # Limita o texto enviado no prompt
        
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=prompt)
        ]

        try:
            response = self.llm.invoke(messages)
            content = response.content
            
            # Lógica de parsing robusta para o JSON
            match = re.search(r'\{.*\}', content, re.DOTALL)
            if match:
                json_data = json.loads(match.group(0))
                concepts = json_data.get("concepts", [])
                if isinstance(concepts, list):
                    # Limpa e filtra os conceitos
                    return [c.strip() for c in concepts if isinstance(c, str) and len(c.strip()) >= MIN_CONCEPT_LENGTH]
            
            logger.warning("O LLM não retornou um JSON válido com a chave 'concepts'.")
            return []

        except Exception as e:
            logger.error(f"Erro durante a chamada ao LLM para extração de conceitos: {e}")
            return []
