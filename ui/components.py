"""
UI components for Project Forclusion — Visualizações e displays para Streamlit.

Este módulo foi atualizado para ser resiliente a diferentes layouts de pacote
(`forclusion.*` ou imports top-level `core.*`) e para fornecer saídas robustas
em ambientes de teste sem dependências pesadas (ex: stub de streamlit).

Funções principais:
- create_network_visualization(sim, ...)
- create_metrics_dashboard(sim)
- create_interpretation_display(report)

Assegura coordenadas sincronizadas entre nós e rótulos, desenha brilhos energéticos
para arestas de alta energia, e exporta os dados brutos como JSON no UI.
"""

from typing import Dict, List, Optional, Tuple, Any
import json
import logging

# Import visualização / UI
try:
    import streamlit as st
except Exception:
    # cria um stub mínimo para permitir importação em ambientes de teste
    class _STStub:
        def __getattr__(self, name):
            def _noop(*a, **k):
                return None
            return _noop
    st = _STStub()

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# networkx é opcional em testes, mas preferimos importar se disponível
try:
    import networkx as nx
except Exception:
    nx = None

# Importa funções e classes do projeto com fallback para nomes de pacote diferentes
import importlib

def _import_candidate(module_name: str, attribute: Optional[str] = None):
    """Tenta importar um módulo/atributo de várias localizações possíveis.
    Primeiro tenta com o prefixo 'forclusion.', depois sem prefixo.
    Retorna o módulo/atributo ou None se não encontrado."""
    candidates = [f"forclusion.{module_name}", module_name]
    for cand in candidates:
        try:
            mod = importlib.import_module(cand)
            if attribute:
                return getattr(mod, attribute)
            return mod
        except Exception:
            continue
    return None

# Importa tipos centrais com fallback
LacanianEthicalNetwork = _import_candidate('core.simulation', 'LacanianEthicalNetwork')
InterpretationReport = _import_candidate('core.interpreter', 'InterpretationReport')
compute_semantic_layout = _import_candidate('core.layout', 'compute_semantic_layout')

# Importa configurações com fallback
_config_mod = _import_candidate('config')
if _config_mod is None:
    _config_mod = _import_candidate('forclusion.config')

# Defaults caso config não esteja disponível
COLOR_PALETTE = getattr(_config_mod, 'COLOR_PALETTE', {
    'primary': '#FF6B6B', 'secondary': '#4ECDC4', 'positive': '#45B7D1',
    'negative': '#96CEB4', 'neutral': '#FFEAA7', 'background': '#2C3E50',
    'accent': '#f59e0b'
})
NODE_SIZE_RANGE = getattr(_config_mod, 'NODE_SIZE_RANGE', (20, 120))
J = getattr(_config_mod, 'J', 1.0)

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Helpers seguros ---

def safe_get_attribute(obj: Any, attr: str, default: Any = None) -> Any:
    """Acesso seguro a atributos com logging."""
    try:
        return getattr(obj, attr, default)
    except Exception as e:
        logger.debug(f"Atributo {attr} indisponível em objeto {type(obj)}: {e}")
        return default


def safe_get_spins(sim: Any, node_id: int) -> int:
    """Acesso seguro aos spins dos nós. Retorna 0 se não disponível."""
    try:
        spins = safe_get_attribute(sim, 'spins', None)
        if spins is None:
            return 0
        if isinstance(spins, dict):
            return int(spins.get(node_id, 0))
        if isinstance(spins, (list, tuple, np.ndarray)):
            if 0 <= node_id < len(spins):
                return int(spins[node_id])
        return 0
    except Exception as e:
        logger.warning(f"Erro ao obter spin para nó {node_id}: {e}")
        return 0

# --- Visualização da rede ---

def create_network_visualization(
    sim: Any,
    force_recompute: bool = False,
    size_scale: float = 1.0,
    node_opacity: float = 0.65
) -> go.Figure:
    """Gera visualização Plotly da rede semântica.

    - Garante que as coordenadas usadas para markers são as mesmas dos rótulos.
    - Desenha brilhos energéticos para arestas com energia significativa.
    - Fallbacks para ambiente sem networkx ou layout disponível.
    """
    logger.info("Criando visualização da rede")

    graph = safe_get_attribute(sim, 'graph', None)
    if graph is None or (hasattr(graph, 'number_of_nodes') and graph.number_of_nodes() == 0):
        return _create_empty_figure()

    # calcula layout
    if callable(compute_semantic_layout):
        try:
            pos, node_attrs = compute_semantic_layout(sim)
        except Exception as e:
            logger.warning(f"compute_semantic_layout falhou: {e}")
            # fallback: coloca nós em círculo
            if nx is not None:
                try:
                    pos = nx.spring_layout(graph)
                    node_attrs = {'sizes': {}, 'labels': {}}
                except Exception:
                    # layout trivial
                    nodes = list(graph.nodes())
                    pos = {n: (i, 0) for i, n in enumerate(nodes)}
                    node_attrs = {'sizes': {}, 'labels': {}}
            else:
                nodes = list(graph.nodes())
                pos = {n: (i, 0) for i, n in enumerate(nodes)}
                node_attrs = {'sizes': {}, 'labels': {}}
    else:
        # sem função de layout: tenta layout do networkx, senão layouts triviais
        if nx is not None:
            try:
                pos = nx.spring_layout(graph)
                node_attrs = {'sizes': {}, 'labels': {}}
            except Exception:
                nodes = list(graph.nodes())
                pos = {n: (i, 0) for i, n in enumerate(nodes)}
                node_attrs = {'sizes': {}, 'labels': {}}
        else:
            nodes = list(graph.nodes())
            pos = {n: (i, 0) for i, n in enumerate(nodes)}
            node_attrs = {'sizes': {}, 'labels': {}}

    sizes = node_attrs.get('sizes', {})
    labels = node_attrs.get('labels', {})

    edge_traces, energia_count = _create_edge_traces(sim, graph, pos)
    node_trace, anchor_count = _create_node_trace(sim, graph, pos, sizes, labels, size_scale, node_opacity)
    fig = _assemble_final_figure(edge_traces, node_trace, energia_count, anchor_count)
    return fig


def _create_empty_figure() -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        title_text="🌌 Rede Vazia: Aguardando análise de um texto.",
        xaxis={'showgrid': False, 'zeroline': False, 'showticklabels': False},
        yaxis={'showgrid': False, 'zeroline': False, 'showticklabels': False},
        plot_bgcolor=COLOR_PALETTE.get('background', '#0E1117'),
        paper_bgcolor=COLOR_PALETTE.get('background', '#0E1117'),
        font_color='white',
        height=600
    )
    return fig


def _create_error_figure(error_msg: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        title_text=f"❌ Erro na Visualização: {error_msg}",
        xaxis={'showgrid': False, 'zeroline': False, 'showticklabels': False},
        yaxis={'showgrid': False, 'zeroline': False, 'showticklabels': False},
        plot_bgcolor=COLOR_PALETTE.get('background', '#0E1117'),
        paper_bgcolor=COLOR_PALETTE.get('background', '#0E1117'),
        font_color='white',
        height=600
    )
    return fig


def _create_edge_traces(sim: Any, graph: Any, pos: Dict[int, Tuple[float, float]]) -> Tuple[List[go.Scatter], int]:
    edge_traces: List[go.Scatter] = []
    ENERGY_THRESHOLD = 0.001
    J_constant = safe_get_attribute(sim, 'J', J)
    energia_count = 0
    node_to_name = safe_get_attribute(sim, 'node_to_name', {}) or {}

    # primeira passada: brilhos energéticos
    for u, v, data in graph.edges(data=True):
        if u not in pos or v not in pos:
            continue
        try:
            weight = float(data.get('weight', 0.0))
        except Exception:
            weight = 0.0
        spin_u = safe_get_spins(sim, u)
        spin_v = safe_get_spins(sim, v)
        edge_energy = abs(-J_constant * weight * spin_u * spin_v)
        if edge_energy > ENERGY_THRESHOLD:
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            energia_count += 1
            glow_intensity = min(0.9, edge_energy * 3)
            glow_width = max(6, 6 + abs(weight) * 8)
            glow_color = f"rgba(255, 215, 0, {glow_intensity})"
            name_u = node_to_name.get(u, f"Nó_{u}")
            name_v = node_to_name.get(v, f"Nó_{v}")
            edge_traces.append(go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode='lines',
                line=dict(width=glow_width, color=glow_color),
                hoverinfo='text',
                text=f"⚡ ENERGIA: {edge_energy:.3f}<br>{name_u} ↔ {name_v}",
                showlegend=False,
                opacity=0.8
            ))

    # segunda passada: arestas normais
    for u, v, data in graph.edges(data=True):
        if u not in pos or v not in pos:
            continue
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        try:
            weight = float(data.get('weight', 0.0))
        except Exception:
            weight = 0.0
        color = COLOR_PALETTE.get('negative', '#ef4444') if weight < 0 else COLOR_PALETTE.get('positive', '#51cf66')
        width = max(1.0, 1.0 + min(2.0, abs(weight) * 2.0))
        name_u = node_to_name.get(u, f"Nó_{u}")
        name_v = node_to_name.get(v, f"Nó_{v}")
        hover_text = f"{name_u} ↔ {name_v}: {weight:.3f}"
        edge_traces.append(go.Scatter(
            x=[x0, x1, None],
            y=[y0, y1, None],
            line=dict(width=width, color=color),
            hoverinfo='text',
            text=hover_text,
            mode='lines',
            showlegend=False,
            opacity=0.4
        ))

    return edge_traces, energia_count


def _create_node_trace(
    sim: Any,
    graph: Any,
    pos: Dict[int, Tuple[float, float]],
    sizes: Dict[int, float],
    labels: Dict[int, str],
    size_scale: float,
    node_opacity: float
) -> Tuple[go.Scatter, int]:
    node_x: List[float] = []
    node_y: List[float] = []
    node_hovertext: List[str] = []
    node_colors: List[str] = []
    node_sizes_scaled: List[int] = []
    node_labels_text: List[str] = []

    try:
        centrality = nx.degree_centrality(graph) if nx is not None and graph.number_of_nodes() > 0 else {}
    except Exception as e:
        logger.debug(f"Erro ao calcular centralidade: {e}")
        centrality = {}

    anchor_nodes = safe_get_attribute(sim, 'anchor_nodes', {}) or {}
    anchor_ids = set()
    try:
        if isinstance(anchor_nodes, dict):
            anchor_ids.update(anchor_nodes.values())
        else:
            anchor_ids.update(list(anchor_nodes))
    except Exception as e:
        logger.debug(f"Erro processando anchor_nodes: {e}")

    node_to_name = safe_get_attribute(sim, 'node_to_name', {}) or {}

    for n in graph.nodes():
        if n not in pos:
            logger.debug(f"Nó {n} não encontrado em pos")
            continue
        x, y = pos[n]
        node_x.append(float(x))
        node_y.append(float(y))
        spin = safe_get_spins(sim, n)
        if n in anchor_ids:
            color = COLOR_PALETTE.get('accent', '#f59e0b')
        elif spin == 1:
            color = COLOR_PALETTE.get('primary', '#3b82f6')
        elif spin == -1:
            color = COLOR_PALETTE.get('negative', '#ef4444')
        else:
            color = COLOR_PALETTE.get('secondary', '#6b7280')
        node_colors.append(color)
        default_size = NODE_SIZE_RANGE[0] if NODE_SIZE_RANGE else 30
        base_size = sizes.get(n, default_size)
        if n in anchor_ids:
            base_size *= 1.2
        scaled_size = max(10, int(base_size * size_scale))
        node_sizes_scaled.append(scaled_size)
        name = node_to_name.get(n, f"Nó_{n}")
        degree = graph.degree(n) if hasattr(graph, 'degree') else 0
        centrality_score = centrality.get(n, 0)
        hover_parts = [
            f"<b>{name}</b>",
            f"ID: {n}",
            f"Spin: <b>{spin}</b>",
            f"Grau: {degree}",
            f"Centralidade: {centrality_score:.3f}"
        ]
        if n in anchor_ids:
            hover_parts.append("<b>⚓ ÂNCORA</b>")
        node_hovertext.append("<br>".join(hover_parts))
        should_show_label = (
            n in anchor_ids or
            labels.get(n, "") != "" or
            centrality_score > 0.15 or
            len(name) <= 15
        )
        display_name = name if len(name) <= 20 else f"{name[:17]}..."
        node_labels_text.append(display_name if should_show_label else "")

    if not node_x:
        logger.warning("Nenhum nó válido encontrado para traço de nós")
        return go.Scatter(x=[], y=[], mode='markers+text', showlegend=False), len(anchor_ids)

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode='markers+text',
        hoverinfo='text',
        hovertext=node_hovertext,
        text=node_labels_text,
        textposition='top center',
        textfont=dict(size=12, color='white', family='Arial Black'),
        marker=dict(size=node_sizes_scaled, color=node_colors, opacity=node_opacity, line=dict(width=2, color='rgba(255,255,255,0.4)')),
        showlegend=False
    )

    return node_trace, len(anchor_ids)


def _assemble_final_figure(edge_traces: List[go.Scatter], node_trace: go.Scatter, energia_count: int, anchor_count: int) -> go.Figure:
    all_traces = edge_traces + [node_trace]
    fig = go.Figure(data=all_traces)
    title_text = f"🌌 Galáxia Semântica — {energia_count} Esferas Energéticas | {anchor_count} Âncoras Gravitacionais"
    fig.update_layout(
        showlegend=False,
        hovermode='closest',
        margin=dict(b=20, l=5, r=5, t=40),
        plot_bgcolor=COLOR_PALETTE.get('background', '#0E1117'),
        paper_bgcolor=COLOR_PALETTE.get('background', '#0E1117'),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=700,
        title_text=title_text,
        title_font=dict(color='white', size=16),
        font_color='white'
    )
    return fig


def create_metrics_dashboard(sim: Any) -> go.Figure:
    logger.info("Criando dashboard de métricas")
    try:
        metrics = sim.metrics() if hasattr(sim, 'metrics') else {}
    except Exception as e:
        logger.warning(f"Erro ao obter métricas: {e}")
        metrics = {"tension": 0.0, "M": 0.0, "E": 0.0}

    tension = float(metrics.get('tension', 0.0))
    magnetization = float(metrics.get('M', 0.0))
    energy = float(metrics.get('E', 0.0))
    energy_hist = list(safe_get_attribute(sim, 'energy_history', []))

    fig = make_subplots(
        rows=2, cols=3,
        row_heights=[0.7, 0.3],
        column_widths=[0.33, 0.33, 0.34],
        specs=[[{"type": "scatter", "colspan": 3}, None, None],
               [{"type": "indicator"}, {"type": "indicator"}, {"type": "indicator"}]],
        subplot_titles=("Evolução da Energia do Sistema", "", "", "Tensão Sistêmica", "Magnetização", "Energia Total")
    )

    if energy_hist and len(energy_hist) > 0:
        fig.add_trace(go.Scatter(x=list(range(len(energy_hist))), y=energy_hist, mode='lines+markers', name='Energia',
                                 line=dict(color=COLOR_PALETTE.get('primary', '#FF6B6B'), width=3),
                                 marker=dict(size=6, color=COLOR_PALETTE.get('secondary', '#4ECDC4')),
                                 fill='tonexty', fillcolor='rgba(255, 107, 107, 0.1)'), row=1, col=1)
    else:
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 0], mode='lines', name='Sem dados',
                                 line=dict(color='rgba(255,255,255,0.3)', width=1)), row=1, col=1)

    fig.add_trace(go.Indicator(mode="number+gauge", value=tension,
                               title={'text': "Tensão", 'font': {'size': 14, 'color': 'white'}},
                               number={'font': {'size': 20, 'color': 'white'}, 'valueformat': '.3f'},
                               gauge={'axis': {'range': [0, 1], 'tickcolor': 'white', 'tickfont': {'size': 10, 'color': 'white'}},
                                      'bar': {'color': COLOR_PALETTE.get('primary', '#FF6B6B')}, 'bgcolor': "rgba(0,0,0,0.4)",
                                      'bordercolor': "rgba(255,255,255,0.3)", 'borderwidth': 2}), row=2, col=1)

    fig.add_trace(go.Indicator(mode="number", value=magnetization,
                               title={'text': "Magnetização", 'font': {'size': 14, 'color': 'white'}},
                               number={'font': {'size': 24, 'color': COLOR_PALETTE.get('secondary', '#4ECDC4')}, 'valueformat': '.3f'}), row=2, col=2)

    fig.add_trace(go.Indicator(mode="number", value=energy,
                               title={'text': "Energia", 'font': {'size': 14, 'color': 'white'}},
                               number={'font': {'size': 24, 'color': COLOR_PALETTE.get('positive', '#45B7D1')}, 'valueformat': '.2f'}), row=2, col=3)

    fig.update_layout(title={'text': "📊 Métricas da Simulação Gravitacional", 'font': {'color': 'white', 'size': 18}, 'x': 0.5, 'xanchor': 'center'},
                      height=450, margin=dict(l=30, r=30, t=60, b=30), paper_bgcolor=COLOR_PALETTE.get('background', '#2C3E50'),
                      plot_bgcolor=COLOR_PALETTE.get('background', '#2C3E50'), font_color='white', showlegend=False)

    fig.update_yaxes(title_text="Energia", title_font_color='white', tickfont_color='white', gridcolor='rgba(255,255,255,0.1)', row=1, col=1)
    fig.update_xaxes(title_text="Passos da Simulação", title_font_color='white', tickfont_color='white', gridcolor='rgba(255,255,255,0.1)', row=1, col=1)

    return fig


def create_interpretation_display(report: Any):
    """Renderiza o relatório de interpretação com melhor formatação."""
    # Renderiza apenas uma vez a narrativa e o relatório técnico
    persona_narrative = getattr(st.session_state, 'persona_narrative', None)
    if persona_narrative:
        st.markdown("#### 🎭 Reflexão da Persona Analítica")
        st.info(persona_narrative)
        st.markdown("---")

    # Relatório técnico detalhado, sem duplicação de título
    if report and hasattr(report, 'summary') and report.summary:
        with st.expander("📋 Relatório Técnico Detalhado", expanded=True):
            # Remove o título duplicado se presente
            summary = report.summary
            if summary.startswith("## "):
                summary = summary.split("\n", 1)[-1]
            st.markdown(summary)
    else:
        st.warning("Relatório técnico não disponível. Gere uma interpretação primeiro.")

    # Dados brutos
    if report and hasattr(report, 'raw_data') and report.raw_data:
        with st.expander("🔬 Dados Brutos do Sistema", expanded=False):
            try:
                st.json(report.raw_data)
            except Exception:
                st.code(json.dumps(report.raw_data, ensure_ascii=False, indent=2))
            try:
                json_bytes = json.dumps(report.raw_data, ensure_ascii=False, indent=2).encode('utf-8')
                st.download_button("📥 Baixar Dados Brutos (JSON)", data=json_bytes, file_name="dados_brutos_forclusion.json", mime="application/json")
            except Exception as e:
                logger.debug("Falha ao criar botão de download de JSON: %s", e)
    else:
        st.warning("Dados brutos não disponíveis.")

