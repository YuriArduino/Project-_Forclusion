# forclusion/main.py

"""
Ponto de Entrada Principal para o Project Forclusion.

Este script inicializa e executa a interface do usuário (UI) construída com Streamlit,
orquestrando os componentes de backend (simulação, processamento de texto, interpretação)
através da classe StreamlitDashboard.

Para iniciar a aplicação, execute no terminal a partir do diretório raiz do projeto:
$ streamlit run main.py
"""

import logging
from dotenv import load_dotenv
load_dotenv()
from ui.dashboard import StreamlitDashboard
from config import LOG_LEVEL, PROJECT_NAME

def setup_logging():
    """
    Configura o sistema de logging para a aplicação.
    Isso ajuda a ver mensagens informativas e erros no terminal onde o
    Streamlit está rodando.
    """

    logging.basicConfig(
        level=LOG_LEVEL.upper(),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logging.getLogger("streamlit").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)


def main():
    """
    Função principal que configura e executa o dashboard do Streamlit.
    """
    load_dotenv()

    # 1. Configura o logging para toda a aplicação.
    setup_logging()
    
    # 2. Loga o início da aplicação.
    logging.info(f"--- Iniciando a aplicação: {PROJECT_NAME} ---")
    
    # 3. Cria uma instância da classe principal do dashboard.
    #    Esta classe contém toda a lógica da interface e da interação.
    dashboard = StreamlitDashboard()
    
    # 4. Executa o método principal que renderiza a página.
    dashboard.run()
    
    # 5. Loga o fim (embora com Streamlit, isso só aconteça quando o script for interrompido).
    logging.info(f"--- Aplicação {PROJECT_NAME} finalizada ---")


if __name__ == "__main__":
    # Este bloco garante que a função main() seja chamada quando o script
    # é executado diretamente.
    main()
