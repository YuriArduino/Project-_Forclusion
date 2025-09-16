# forclusion/ui/dashboard.py
"""
Dashboard Principal do Projeto Forclusion.
Versão: abordagem sem rerun (remove st.rerun / experimental_rerun),
placeholders estáveis, animação em batches, controles no header do grafo.
"""

import time
from typing import Dict, List, Any, Optional
import streamlit as st
from config import (
    PAGE_TITLE, PAGE_ICON, LAYOUT, ALLOWED_FILE_TYPES,
    CORE_CONCEPTS, INITIAL_TEMPERATURE
)
from core.simulation import LacanianEthicalNetwork
from core.text_processor import TextProcessor
from core.interpreter import get_interpreter, InterpretationReport
from ui.components import create_network_visualization, create_metrics_dashboard, create_interpretation_display
from core.persona import get_persona_agent

@st.cache_resource
def get_text_processor_instance() -> TextProcessor:
    return TextProcessor()

class StreamlitDashboard:
    def initialize_analysis(self, controls: Dict[str, Any]) -> Dict[str, Any]:
        text = self._process_files(controls['uploaded_files'])
        if not text:
            return {}
        concepts = self._extract_concepts(text, controls['max_concepts'])
        if not concepts:
            return {}
        simulation = self._initialize_simulation(text, concepts, controls['temperature'])
        if not simulation:
            return {}
        st.session_state.text_content = text
        st.session_state.extracted_concepts = concepts
        st.session_state.simulation = simulation
        st.session_state.analysis_complete = True
        st.session_state.is_running = False
        st.session_state.step_count = getattr(simulation, 'step_count', 0)
        st.success("✅ Análise inicial concluída! A simulação interativa está pronta.")
        st.rerun()
        # No return needed after rerun; always return a dict for type safety

    def run_main_interface(self, controls: Dict[str, Any]):
        tab_labels = ["🌌 Simulação Interativa", "📜 Análise & Relatório"]
        tabs = st.tabs(tab_labels)
        sim = st.session_state.get('simulation', None)
        # Tab 0: Simulação Interativa
        with tabs[0]:
            if sim:
                self.render_simulation_tab(sim, controls)
            else:
                st.info("Nenhuma simulação disponível.")
        # Tab 1: Análise & Relatório
        with tabs[1]:
            st.subheader("📜 Análise do Discurso")
            if st.session_state.get('interpretation_report'):
                st.markdown("---")
                create_interpretation_display(st.session_state.interpretation_report)
                report_text = getattr(st.session_state.interpretation_report, 'summary', None)
                if report_text:
                    st.download_button(
                        label="📥 Baixar Relatório (Markdown)",
                        data=report_text,
                        file_name="relatorio_forclusion.md",
                        mime="text/markdown"
                    )
            else:
                st.info("Use o botão na barra lateral para gerar o relatório.")
    def __init__(self):
        self.text_processor = get_text_processor_instance()
        self.interpreter = get_interpreter()
        self.persona = get_persona_agent()
        self.setup_page_config()

    def setup_page_config(self):
        st.set_page_config(page_title=PAGE_TITLE, page_icon=PAGE_ICON, layout=LAYOUT)

    def render_header(self):
        st.title(PAGE_TITLE)
        st.markdown(
            "Uma ferramenta de análise que revela as tensões e estruturas simbólicas ocultas em qualquer texto. "
            "Faça upload de um documento, observe a rede dinâmica de conceitos e receba uma interpretação gerada por IA."
        )
        try:
            st.divider()
        except Exception:
            st.markdown("---")

    def render_sidebar(self) -> Dict[str, Any]:
        """Renderiza a barra lateral com controles fixos (sempre na mesma ordem)."""
        st.sidebar.header("Painel de Controle")

        st.sidebar.subheader("1. Fonte do Texto")
        uploaded_files = st.sidebar.file_uploader(
            "Faça upload de um ou mais documentos",
            type=[ext.strip('.') for ext in ALLOWED_FILE_TYPES],
            accept_multiple_files=True,
            help=f"Tipos permitidos: {', '.join(ALLOWED_FILE_TYPES)}"
        )
        # Extrai nomes dos arquivos enviados
        if uploaded_files:
            if isinstance(uploaded_files, list):
                st.session_state.uploaded_file_names = [f.name for f in uploaded_files]
            else:
                st.session_state.uploaded_file_names = [uploaded_files.name]
        else:
            st.session_state.uploaded_file_names = []

        start_graph_button = st.sidebar.button("🧩 Inicializar criação do grafo", use_container_width=True, type="primary", key="start_graph")
        if start_graph_button:
            st.session_state.action_state = 'initialize_graph'

        analysis_enabled = st.session_state.get('analysis_complete', False)
        start_analysis_button = st.sidebar.button(
            "📝 Iniciar análise do discurso aprofundada",
            use_container_width=True,
            type="secondary",
            key="start_analysis",
            disabled=not analysis_enabled
        )
        if start_analysis_button:
            st.session_state.action_state = 'run_analysis'

        st.sidebar.subheader("2. Parâmetros da Simulação")
        temperature = st.sidebar.slider(
            "🌡️ Temperatura (Agitação)", 0.01, 5.0, INITIAL_TEMPERATURE, 0.01,
            help="Controla a aleatoriedade e a 'fluidez' do sistema."
        )
        max_concepts = st.sidebar.slider(
            "🧠 Nº de Conceitos Extraídos", 4, 20, 12,
            help="Quantos conceitos-chave o sistema deve extrair do seu texto."
        )

        st.sidebar.subheader("3. Ajustes Visuais")
        if 'viz_size_scale' not in st.session_state:
            st.session_state.viz_size_scale = 1.0
        if 'viz_node_opacity' not in st.session_state:
            st.session_state.viz_node_opacity = 0.7

        size_scale = st.sidebar.slider(
            "📏 Escala de Tamanho dos Nós",
            min_value=0.5, max_value=3.0,
            value=st.session_state.viz_size_scale,
            step=0.1,
            key="size_scale_slider",
            help="Ajusta o tamanho visual dos nós da rede."
        )
        node_opacity = st.sidebar.slider(
            "💧 Opacidade dos Nós",
            min_value=0.1, max_value=1.0,
            value=st.session_state.viz_node_opacity,
            step=0.05,
            key="opacity_slider",
            help="Controla a transparência dos nós."
        )

        st.session_state.viz_size_scale = size_scale
        st.session_state.viz_node_opacity = node_opacity

        # Controles de animação ajustáveis em runtime (úteis para tuning)
        st.sidebar.markdown("---")
        st.sidebar.subheader("4. Controle de Animação (Batch)")
        batch_frames = st.sidebar.slider("Frames por batch", 1, 20, 5, 1, key="batch_frames")
        frame_sleep_ms = st.sidebar.slider("Delay entre frames (ms)", 0, 200, 50, 5, key="frame_sleep_ms")

        # Debug info (sempre presente em mesma posição)
        st.sidebar.markdown("---")
        st.sidebar.subheader("🔍 Debug Info")
        if 'simulation' in st.session_state:
            sim = st.session_state.simulation
            st.sidebar.caption(f"Seed: {getattr(sim, 'seed', 'N/A')}")
            if hasattr(sim, 'anchor_nodes'):
                    anchor_count = len(sim.anchor_nodes) if sim.anchor_nodes else 0
                    st.sidebar.caption(f"Âncoras: {anchor_count}")
            if hasattr(sim, 'graph') and sim.graph:
                    node_count = sim.graph.number_of_nodes() if sim.graph else None
                    st.sidebar.caption(f"Nós no grafo: {node_count}" if node_count is not None else "Nós no grafo: N/A")
        else:
            st.sidebar.caption("Nenhuma simulação carregada.")



        return {
            'uploaded_files': uploaded_files,
            'temperature': temperature,
            'max_concepts': max_concepts,
            'start_graph_button_clicked': start_graph_button,
            'start_analysis_button_clicked': start_analysis_button,
            'size_scale': size_scale,
            'node_opacity': node_opacity,
            'batch_frames': batch_frames,
            'frame_sleep_ms': frame_sleep_ms
        }


    def _process_files(self, uploaded_files: List[Any]) -> Optional[str]:
        if not uploaded_files:
            st.warning("Por favor, faça o upload de pelo menos um arquivo para iniciar.")
            return None
        with st.spinner("📖 Lendo e extraindo texto dos documentos..."):
            text = self.text_processor.process_files(uploaded_files)
        if text:
            st.info(f"📄 Texto extraído com sucesso ({len(text):,} caracteres).")
            return text
        else:
            st.error("❌ Não foi possível extrair texto dos arquivos fornecidos.")
            return None

    def _extract_concepts(self, text: str, max_concepts: int) -> Optional[List[str]]:
        with st.spinner("🤖 Usando IA para extrair os conceitos-chave do texto..."):
            concepts = self.text_processor.extract_concepts_with_llm(text, max_concepts)
        if concepts:
            st.info(f"🧠 Conceitos extraídos: **{', '.join(concepts)}**")
            return concepts
        else:
            st.error("❌ A IA não conseguiu extrair conceitos do texto. Tente outro documento.")
            return None

    def _initialize_simulation(self, text: str, concepts: List[str], temperature: float) -> Optional[LacanianEthicalNetwork]:
        with st.spinner("🌌 Construindo a rede de conceitos..."):
            try:
                import hashlib
                # Seed determinístico baseado no texto
                seed = int(hashlib.md5(text.encode()).hexdigest(), 16) % (2**32)
                sim = LacanianEthicalNetwork(text_content=text, concepts=concepts, initial_temp=temperature, seed=seed)
                return sim
            except Exception as e:
                st.error(f"Erro ao inicializar simulação: {e}")
                return None
            if st.sidebar.button("🧠 Gerar Interpretação Profunda", use_container_width=True, type="primary", key="generate_interpretation_sidebar"):
                snapshot = st.session_state.simulation.snapshot()
                from ui.report_cache import load_report_from_cache, save_report_to_cache
                cached = load_report_from_cache(snapshot)
                if cached:
                    report, narrative = cached
                else:
                    with st.spinner("🔍 O agente intérprete está analisando a rede..."):
                        report = self.interpreter.interpret_simulation(snapshot)
                    with st.spinner("💭 A Persona está refletindo..."):
                        narrative = self.persona.generate_narrative(report)
                    save_report_to_cache(snapshot, report, narrative)
                st.session_state.interpretation_report = report
                st.session_state.persona_narrative = narrative
                interpretation_button_clicked = True

        return {
            'uploaded_files': uploaded_files,
            'temperature': temperature,
            'max_concepts': max_concepts,
            'start_button_clicked': start_button,
            'size_scale': size_scale,
            'node_opacity': node_opacity,
            'batch_frames': batch_frames,
            'frame_sleep_ms': frame_sleep_ms,
            'interpretation_button_clicked': interpretation_button_clicked
        }
        tabs = st.tabs(tab_labels)
        # Tab 0: Simulação Interativa
        with tabs[0]:
            self.render_simulation_tab(sim, controls)
        # Tab 1: Análise & Relatório
        with tabs[1]:
            st.subheader("📜 Análise do Discurso")
            if st.session_state.get('interpretation_report'):
                st.markdown("---")
                create_interpretation_display(st.session_state.interpretation_report)
                report_text = getattr(st.session_state.interpretation_report, 'summary', None)
                if report_text:
                    st.download_button(
                        label="📥 Baixar Relatório (Markdown)",
                        data=report_text,
                        file_name="relatorio_forclusion.md",
                        mime="text/markdown"
                    )
            else:
                st.info("Use o botão na barra lateral para gerar o relatório.")

    def render_simulation_tab(self, sim: LacanianEthicalNetwork, controls: Dict[str, Any]):
        """Renderiza a aba de simulação com controles no header do grafo.
           NÃO usa rerun; usa placeholders e um batch loop que roda dentro da mesma execução."""
        st.subheader("🌌 Visualização da Rede Dinâmica")

        # Placeholders locais (são recriados sempre na mesma posição e ordem)
        header_container = st.container()   # header do grafo (com controles)
        graph_container = st.container()    # area do grafo
        metrics_container = st.container()  # area de métricas
        info_container = st.container()     # area de mensagens/erros

        # HEADER: controles acima do grafo
        with header_container:
            cols = st.columns([0.9, 0.9, 0.9, 1.8])
            # Play / Pause (altera session_state.is_running sem chamar rerun)
            with cols[0]:
                # usamos uma chave fixa para não criar widgets condicionais com ordem variável
                if st.button("⏯️ Play / Pause", key="play_pause_header"):
                    st.session_state.is_running = not st.session_state.get('is_running', False)
                    # NÃO chamamos rerun aqui — Streamlit vai reexecutar o script quando houver interação
            # Recalcular layout
            with cols[1]:
                if st.button("🔄 Recalcular Layout", key="reset_layout_header"):
                    if hasattr(sim, '_layout_dirty'):
                        sim._layout_dirty = True
                    st.success("Layout marcado para recálculo.")
                    # sem rerun
            # Reset simulação
            with cols[2]:
                if st.button("⏮️ Reset Simulação", key="reset_simulation_header"):
                    try:
                        new_sim = LacanianEthicalNetwork(
                            text_content=st.session_state.get('text_content', ""),
                            concepts=st.session_state.get('extracted_concepts', []),
                            initial_temp=controls.get('temperature', INITIAL_TEMPERATURE)
                        )
                        if hasattr(new_sim, '_layout_dirty'):
                            new_sim._layout_dirty = True
                        st.session_state.simulation = new_sim
                        st.session_state.is_running = False
                        st.session_state.step_count = getattr(new_sim, 'step_count', 0)
                        st.success("Simulação reiniciada.")
                    except Exception as e:
                        st.error(f"Erro ao reiniciar simulação: {e}")
            # Status
            with cols[3]:
                st.caption(f"🎲 Seed: `{getattr(sim, 'seed', 'N/A')}`")
                st.caption(f"📈 Frame: {getattr(sim, 'step_count', st.session_state.get('step_count', 0))}")
                anchor_count = getattr(sim, 'anchor_count', None)
                if anchor_count is not None:
                    st.caption(f"⚓ Âncoras: {anchor_count}")

        # Espaço
        st.markdown("")

        # GRAFO: desenha inicialmente (ou atualiza)
        with graph_container:
            try:
                fig_net = create_network_visualization(
                    sim,
                    size_scale=controls.get('size_scale', st.session_state.viz_size_scale),
                    node_opacity=controls.get('node_opacity', st.session_state.viz_node_opacity)
                )
                graph_placeholder = st.empty()
                graph_placeholder.plotly_chart(fig_net, use_container_width=True)
            except Exception as e:
                info_container.error(f"❌ Erro ao gerar visualização: {e}")
                graph_placeholder = st.empty()

        # METRICS
        with metrics_container:
            try:
                fig_metrics = create_metrics_dashboard(sim)
                metrics_placeholder = st.empty()
                metrics_placeholder.plotly_chart(fig_metrics, use_container_width=True)
            except Exception as e:
                info_container.error(f"❌ Erro ao gerar métricas: {e}")
                metrics_placeholder = st.empty()

        # OUTROS CONCEITOS (expander) — sempre renderizado em mesma ordem
        other_concepts = []
        try:
            node_names = list(sim.node_to_name.values())
            anchor_names = set(getattr(sim, 'anchor_nodes', []))
            other_concepts = [name for name in node_names if name not in anchor_names]
        except Exception:
            other_concepts = []

        if other_concepts:
            with st.expander("🔎 Outros conceitos (forçar metáfora)", expanded=False):
                cols_c = st.columns(5)
                for idx, concept in enumerate(other_concepts[:10]):
                    col = cols_c[idx % len(cols_c)]
                    if col.button(f"💫 {concept}", key=f"force_{concept}"):
                        try:
                            sim.force_metaphor(concept)
                            st.session_state.is_running = False
                            st.success(f"Metáfora forçada: {concept}")
                        except Exception as e:
                            st.error(f"Erro ao forçar metáfora: {e}")

        # ---- LOOP DE ANIMAÇÃO (sem rerun) ----
        # Executa batches dentro da mesma execução para evitar reruns que recarregam layout.
        if st.session_state.get('is_running', False):
            batch_frames = int(controls.get('batch_frames', st.session_state.get('batch_frames', 5)))
            frame_sleep_ms = int(controls.get('frame_sleep_ms', st.session_state.get('frame_sleep_ms', 50)))
            frame_sleep = frame_sleep_ms / 1000.0

            # Importante: todos os elementos do layout já foram criados; atualizamos apenas placeholders
            for _ in range(batch_frames):
                try:
                    sim.run_simulation_frame()
                    # atualiza contador interno
                    st.session_state.step_count = getattr(sim, 'step_count', st.session_state.get('step_count', 0) + 1)

                    # atualiza gráfico e métricas reapontando para os placeholders criados
                    try:
                        fig_net = create_network_visualization(
                            sim,
                            size_scale=st.session_state.viz_size_scale,
                            node_opacity=st.session_state.viz_node_opacity
                        )
                        # atualiza gráfico no placeholder (sem recriar layout)
                        graph_placeholder.plotly_chart(fig_net, use_container_width=True)
                    except Exception as e:
                        info_container.error(f"Erro ao atualizar visualização: {e}")

                    try:
                        fig_metrics = create_metrics_dashboard(sim)
                        metrics_placeholder.plotly_chart(fig_metrics, use_container_width=True)
                    except Exception as e:
                        info_container.error(f"Erro ao atualizar métricas: {e}")

                    # sleep curto dentro do mesmo run (não há rerun)
                    time.sleep(frame_sleep)
                except Exception as e:
                    info_container.error(f"Erro no frame da simulação: {e}")
                    # desliga a animação para evitar loop de erros
                    st.session_state.is_running = False
                    break

            # ao final do batch: NÃO chamamos rerun, deixamos o script terminar normalmente.
            # o próximo avanço (se is_running ainda for True) acontecerá se o usuário interagir
            # (clicar algo). Se desejar animação contínua sem interação, considere usar st_autorefresh
            # opcional — por enquanto mantemos a animação apenas durante a execução do script.


        # ...existing code...

    def reset_action_state(self):
        if 'action_state' not in st.session_state:
            st.session_state.action_state = None

    def run(self):
        self.render_header()
        controls = self.render_sidebar()

        # Initialize action state if not present
        self.reset_action_state()
        
        # Handle actions based on session state
        if st.session_state.get('action_state') == 'initialize_graph' and not st.session_state.get('analysis_complete', False):
            st.session_state.action_state = None  # Reset action state
            self.initialize_analysis(controls)
            
        elif st.session_state.get('action_state') == 'run_analysis' and st.session_state.get('analysis_complete', False):
            st.session_state.action_state = None  # Reset action state
            # Gera análise do discurso aprofundada
            if st.session_state.get('simulation'):
                snapshot = st.session_state.simulation.snapshot()
                from ui.report_cache import load_report_from_cache, save_report_to_cache
                cached = load_report_from_cache(snapshot)
                if cached:
                    report, narrative = cached
                else:
                    with st.spinner("🔍 O agente intérprete está analisando a rede..."):
                        report = self.interpreter.interpret_simulation(snapshot)
                    with st.spinner("💭 A Persona está refletindo..."):
                        narrative = self.persona.generate_narrative(report)
                    save_report_to_cache(snapshot, report, narrative)
                st.session_state.interpretation_report = report
                st.session_state.persona_narrative = narrative

        if st.session_state.get('analysis_complete', False):
            self.run_main_interface(controls)


# Entry point
if __name__ == "__main__":
    dashboard = StreamlitDashboard()
    dashboard.run()
