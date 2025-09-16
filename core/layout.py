# forclusion/core/layout.py - Versão Consolidada com Peso Gravitacional

import numpy as np
import networkx as nx
from typing import Tuple, Dict, Any
from config import NODE_SIZE_RANGE

def _place_anchor_positions(anchor_nodes: Dict[int, str], radius: float = 3.0) -> Dict[int, tuple]:
    """
    Posiciona as âncoras (planetas) uniformemente em uma circunferência.
    """
    keys = list(anchor_nodes) if isinstance(anchor_nodes, dict) else list(anchor_nodes)
    n = len(keys)
    if n == 0:
        return {}
    
    anchor_positions = {}
    for i, node_id in enumerate(keys):
        angle = 2 * np.pi * i / n
        x = radius * np.cos(angle)
        y = radius * np.sin(angle)
        anchor_positions[node_id] = (x, y)
    
    return anchor_positions

def _apply_gravitational_weight(graph: nx.Graph, anchor_ids: list, weight_multiplier: float = 3.0):
    """
    Aplica peso gravitacional aos conceitos âncora, aumentando artificialmente
    suas conexões para criar um efeito de "massa gravitacional".
    """
    # Cria uma cópia do grafo para não modificar o original
    weighted_graph = graph.copy()
    
    for anchor in anchor_ids:
        if anchor not in weighted_graph:
            continue
            
        # Aumenta o peso de todas as arestas conectadas aos âncoras
        for neighbor in weighted_graph.neighbors(anchor):
            if weighted_graph.has_edge(anchor, neighbor):
                current_weight = weighted_graph[anchor][neighbor].get('weight', 1.0)
                weighted_graph[anchor][neighbor]['weight'] = current_weight * weight_multiplier
    
    return weighted_graph

def compute_semantic_layout(sim: Any) -> Tuple[Dict[int, tuple], Dict]:
    """
    Compute a hybrid semantic layout with gravitational weight for anchor concepts.

    Strategy:
    - Identify anchor nodes (core concepts) and give them gravitational weight
    - Place anchors on a circle as initial positions
    - Use spring_layout with weighted edges to create gravitational effect
    - Apply orbital positioning for connected nodes
    - Compute sizes from degree centrality
    - Create selective labels for important nodes

    Returns:
        pos: dict node_id -> (x, y)
        node_attrs: {'sizes': {node: size}, 'labels': {node: label_or_empty}}
    """
    graph = getattr(sim, "graph", None)
    if graph is None or graph.number_of_nodes() == 0:
        return {}, {"sizes": {}, "labels": {}}

    n_nodes = sim.n_nodes if hasattr(sim, "n_nodes") else graph.number_of_nodes()

    # --- Determine anchor nodes (core concepts) ---
    anchor_id_to_name = {}
    if hasattr(sim, "anchor_nodes") and isinstance(sim.anchor_nodes, dict) and sim.anchor_nodes:
        # Se anchor_nodes é name->id, inverte para id->name
        anchor_id_to_name = {v: k for k, v in sim.anchor_nodes.items()}
    else:
        # Fallback: usar core_concepts se disponível
        if hasattr(sim, "name_to_node") and hasattr(sim, "core_concepts"):
            for name in getattr(sim, "core_concepts", [])[:4]:
                nid = sim.name_to_node.get(name)
                if nid is not None:
                    anchor_id_to_name[nid] = name

    anchor_ids = list(anchor_id_to_name.keys())
    
    # --- Apply gravitational weight to anchor concepts ---
    weighted_graph = _apply_gravitational_weight(graph, anchor_ids, weight_multiplier=2.5)

    # --- Initial anchor positions ---
    anchor_positions = _place_anchor_positions(anchor_id_to_name, radius=4.0)

    # --- Spring layout with gravitational weights ---
    k_val = 2.0 / np.sqrt(n_nodes) if n_nodes > 0 else 1.0

    try:
        pos = nx.spring_layout(
            weighted_graph,
            pos=anchor_positions if anchor_positions else None,
            fixed=list(anchor_positions.keys()) if anchor_positions else None,
            k=k_val,
            iterations=150,
            weight='weight',  # Usa os pesos para o layout
            seed=getattr(sim, "seed", 42)
        )
    except Exception as e:
        print(f"Warning: Spring layout failed ({e}), using fallback")
        pos = nx.spring_layout(graph, seed=getattr(sim, "seed", 42))

    # --- Ensure anchors stay in their positions ---
    for node_id, position in anchor_positions.items():
        if node_id in pos:
            pos[node_id] = position

    # --- Apply orbital mechanics to connected nodes ---
    for node in graph.nodes():
        if node in anchor_positions:
            continue  # Skip anchors

        # Find strongest connection to any anchor
        strongest_anchor = None
        max_weight = -float("inf")
        
        for anchor_id in anchor_ids:
            if graph.has_edge(node, anchor_id):
                weight = abs(graph[node][anchor_id].get("weight", 0.0))
                if weight > max_weight:
                    max_weight = weight
                    strongest_anchor = anchor_id

        # Apply orbital positioning
        if strongest_anchor is not None and strongest_anchor in pos:
            anchor_pos = np.array(pos[strongest_anchor])
            current_pos = np.array(pos[node])
            
            # Calculate orbital distance based on connection strength
            base_distance = 0.8 + (1.0 / (max_weight + 0.1))  # Stronger connections = closer orbit
            
            # Add some randomness for natural distribution
            rng = getattr(sim, "rng", None)
            if rng and hasattr(rng, "random"):
                angle_offset = rng.random() * 2 * np.pi
                distance_variation = 0.2 + rng.random() * 0.4
            else:
                angle_offset = np.random.random() * 2 * np.pi
                distance_variation = 0.2 + np.random.random() * 0.4
            
            # Position in orbit around anchor
            direction = current_pos - anchor_pos
            if np.linalg.norm(direction) > 0:
                direction = direction / np.linalg.norm(direction)
            else:
                direction = np.array([np.cos(angle_offset), np.sin(angle_offset)])
            
            orbital_distance = base_distance * distance_variation
            pos[node] = anchor_pos + direction * orbital_distance

    # --- Node sizes based on centrality and anchor status ---
    sizes = {}
    try:
        centrality = nx.degree_centrality(weighted_graph)  # Use weighted graph for centrality
        if centrality:
            vals = list(centrality.values())
            min_c, max_c = min(vals), max(vals)
            min_s, max_s = NODE_SIZE_RANGE if NODE_SIZE_RANGE else (25, 80)
            
            if max_c > min_c:
                for n, c in centrality.items():
                    base_size = min_s + (c - min_c) / (max_c - min_c) * (max_s - min_s)
                    # Give anchor nodes extra size boost
                    if n in anchor_ids:
                        base_size *= 1.3
                    sizes[n] = base_size
            else:
                for n in graph.nodes():
                    base_size = (min_s + max_s) / 2
                    if n in anchor_ids:
                        base_size *= 1.3
                    sizes[n] = base_size
    except Exception as e:
        print(f"Warning: Size calculation failed ({e}), using defaults")
        default_size = (NODE_SIZE_RANGE[0] + NODE_SIZE_RANGE[1]) / 2 if NODE_SIZE_RANGE else 40
        for n in graph.nodes():
            sizes[n] = default_size * 1.3 if n in anchor_ids else default_size

    # --- Labels: anchors always visible + high-degree nodes ---
    labels = {}
    deg = dict(weighted_graph.degree(weight='weight'))  # Use weighted degree
    
    if deg:
        try:
            # Top 15% of nodes by degree get labels
            thresh = np.percentile(list(deg.values()), 85)
        except Exception:
            thresh = max(deg.values()) if deg else 0
        
        for n in graph.nodes():
            node_name = getattr(sim, "node_to_name", {}).get(n, str(n))
            
            # Always label anchors and high-degree nodes
            if n in anchor_ids or deg.get(n, 0) >= thresh:
                labels[n] = node_name
            else:
                labels[n] = ""
    else:
        # Fallback: label all nodes
        for n in graph.nodes():
            labels[n] = getattr(sim, "node_to_name", {}).get(n, str(n))

    node_attrs = {"sizes": sizes, "labels": labels}
    return pos, node_attrs