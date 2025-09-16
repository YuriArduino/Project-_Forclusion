# 🌊 Project Forclusion: O Sismógrafo Lacaniano

**Um laboratório de análise de IA que transforma qualquer texto em uma "galáxia semântica" interativa, revelando as tensões, conflitos e estruturas simbólicas ocultas no discurso.**

---

### [🚀 ACESSE A APLICAÇÃO AO VIVO AQUI 🚀](https://project-forclusion.streamlit.app/)

*(Substitua o link acima pela URL da sua aplicação quando o deploy terminar)*

---

## 🎯 O Conceito Central: Da Análise de Texto à Análise de Psique

Ferramentas de IA tradicionais são boas em dizer *o que* um texto contém, mas falham em capturar *como* ele funciona. Elas extraem fatos, mas ignoram as tensões, as contradições e a "energia" que animam um discurso.

O **Project Forclusion** aborda este problema de uma forma radicalmente diferente. Inspirado na psicanálise lacaniana e na física estatística, ele não trata o texto como um repositório de informações, mas como um **sistema dinâmico com uma "psique" própria**.

Este projeto é um "sismógrafo" que:
1.  **Mapeia a Topografia:** Usa embeddings semânticos para construir uma rede orgânica onde os conceitos do texto são as "massas" e suas inter-relações são as "forças gravitacionais".
2.  **Simula a Dinâmica:** Aplica um motor de simulação (inspirado no modelo de Ising) para observar como a rede evolui, buscando estados de equilíbrio energético e revelando conflitos estruturais.
3.  **Interpreta o Sintoma:** Um agente de IA de múltiplas camadas (orquestrado com LangGraph) analisa o estado da rede e gera dois artefatos: um relatório técnico e uma "reflexão da persona", onde a IA descreve seu próprio estado interno em resposta ao discurso.

O resultado não é uma resposta, mas um **espelho**: uma visualização interativa e uma interpretação profunda das forças inconscientes que estruturam a linguagem.

## ✨ Funcionalidades

*   **Análise de Múltiplos Formatos:** Faça upload de arquivos `.pdf`, `.txt` ou `.docx`.
*   **Extração de Conceitos por IA:** Um LLM Gemini identifica e extrai os conceitos temáticos mais relevantes do seu texto.
*   **Construção de Rede Orgânica:** A topologia da rede e os pesos das conexões são gerados dinamicamente a partir das relações semânticas encontradas no texto, usando embeddings e FAISS.
*   **Simulação Interativa:** Controle a "temperatura" (agitação) do sistema e observe a evolução dos "spins" (afirmação/negação) dos conceitos em tempo real.
*   **Intervenções Metafóricas:** Force uma mudança de perspectiva em um conceito e observe como a perturbação se propaga pela rede.
*   **Análise Triádica (Real, Simbólico, Imaginário):**
    *   **O Real:** A simulação energética e seus dados brutos.
    *   **O Simbólico:** Um relatório técnico e estruturado gerado por um agente intérprete.
    *   **O Imaginário:** Uma reflexão em primeira pessoa gerada por uma "Persona" de IA, que traduz a análise em uma narrativa.

## 🛠️ Stack Tecnológico

*   **Backend & Simulação:** Python, NetworkX, NumPy, UMAP, FAISS
*   **Orquestração de IA:** LangChain, LangGraph
*   **Modelos de Linguagem:** Google Gemini (para interpretação e extração)
*   **Modelos de Embedding:** Hugging Face Sentence Transformers (para a construção da rede)
*   **Interface:** Streamlit, Plotly
*   **Testes:** Pytest, Pytest-Mock

## 🏛️ Arquitetura

O projeto é construído em uma arquitetura modular que espelha a teoria psicanalítica:

*   **`core/simulation.py` (O Real):** O motor da simulação `LacanianEthicalNetwork`.
*   **`core/text_processor.py`:** Módulo para extração de texto e conceitos.
*   **`core/layout.py`:** Gera o layout orgânico do grafo usando UMAP/PCA.
*   **`core/interpreter.py` (O Simbólico):** Agente que gera o relatório técnico.
*   **`core/persona.py` (O Imaginário):** Agente que gera a reflexão em primeira pessoa.
*   **`ui/`:** Módulos da interface Streamlit.

## 🚀 Como Executar Localmente

1.  **Clone o repositório:**
    ```bash
    git clone https://github.com/YuriArduino/Project-Forclusion.git
    cd Project-Forclusion
    ```

2.  **Crie e ative o ambiente virtual:**
    ```bash
    # Usando Conda
    conda create -n forclusion python=3.11
    conda activate forclusion
    ```

3.  **Instale as dependências:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Configure suas chaves de API:**
    *   Crie um arquivo chamado `.env` na raiz do projeto.
    *   Adicione sua(s) chave(s) da API Gemini, separadas por vírgula:
    ```
    GEMINI_API_KEYS="sua_chave_1,sua_chave_2"
    ```

5.  **Execute a aplicação:**
    ```bash
    streamlit run main.py
    ```

## 📜 Licença

Este projeto está licenciado sob a **MIT License**. Veja o arquivo `LICENSE` para mais detalhes.
