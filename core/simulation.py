# forclusion/core/simulation.py

import numpy as np
import networkx as nx
import random
import json
import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Any, Optional
from pathlib import Path

# Imports para a construção da rede orgânica
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.docstore.document import Document

# Importa as configurações centralizadas
from config import (
    CORE_CONCEPTS, CONCEPT_WEIGHTS, INITIAL_TEMPERATURE, DEFAULT_J,
    N_STEPS_PER_FRAME, ENERGY_HISTORY_LENGTH, P_DYNAMIC_EDGE_CHANGE,
    EMBEDDING_MODEL_NAME, API_KEYS, CACHE_DIR, DEFAULT_WEIGHT_RANGE
)

# ... (Helpers de cache e dataclass RNG como antes) ...
@dataclass
class RNG:
    py: random.Random
    np: np.random.Generator

class LacanianEthicalNetwork:
    def __init__(self, text_content: str, concepts: List[str],
                 initial_temp: float = INITIAL_TEMPERATURE, j_const: float = DEFAULT_J, seed: int = 42):
        # Atributos básicos
        self.text_content = text_content
        self.core_concepts = CORE_CONCEPTS
        self.all_concepts = list(dict.fromkeys(self.core_concepts + concepts))
        self.n_nodes = len(self.all_concepts)
        self.temperature = initial_temp
        self.J = j_const
        self.seed = seed
        self.rng = RNG(py=random.Random(seed), np=np.random.default_rng(seed))

        self.energy_history = deque(maxlen=ENERGY_HISTORY_LENGTH)
        self.step_count = 0
        self.dynamic_change_info = ""

        # Mapeamentos de nós
        self.name_to_node = {name: i for i, name in enumerate(self.all_concepts)}
        self.node_to_name = {i: name for name, i in self.name_to_node.items()}
        self.anchor_nodes = {}

        # Inicializa o grafo e constrói a rede
        self._build_network_from_text()

        # Estado inicial dos spins
        self.spins = self.rng.np.choice([-1, 1], size=self.n_nodes) if self.n_nodes > 0 else np.array([])
        self.energy_history.append(self.calculate_energy_ising())

    def _build_network_from_text(self):
        """
        Constrói a rede organicamente (abordagem híbrida), usando FAISS para encontrar
        relações contextuais de forma otimizada.
        """
        print("INFO: Construindo rede orgânica (híbrida) a partir do texto...")
        
        self.graph = nx.Graph()
        self.graph.add_nodes_from(self.name_to_node.values())
        
        # 1. Seleciona o motor de embedding
        embeddings = None
        if EMBEDDING_MODEL_NAME.startswith("models/"):
            if API_KEYS: embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL_NAME, google_api_key=API_KEYS[0])
        else:
            try: embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
            except Exception as e: print(f"ERRO: Falha ao carregar modelo local: {e}")
        
        # 2. Se tivermos embeddings e texto, construímos a rede contextual
        if embeddings and self.text_content.strip():
            text_chunks = [p.strip() for p in self.text_content.split('.') if len(p.strip()) > 20]
            documents = [Document(page_content=chunk, metadata={"doc_id": i}) for i, chunk in enumerate(text_chunks)]
            
            if documents:
                vectorstore = FAISS.from_documents(documents, embeddings)
                
                # Otimização O(N): Faz N buscas de similaridade
                concept_to_relevant_chunks = {}
                for i in range(self.n_nodes):
                    concept = self.node_to_name[i]
                    retrieved_docs = vectorstore.similarity_search(concept, k=10)
                    concept_to_relevant_chunks[i] = {doc.metadata["doc_id"] for doc in retrieved_docs}
                
                # Calcula pesos com base na interseção
                for i in range(self.n_nodes):
                    for j in range(i + 1, self.n_nodes):
                        chunks1 = concept_to_relevant_chunks[i]
                        chunks2 = concept_to_relevant_chunks[j]
                        intersection = chunks1.intersection(chunks2)
                        if intersection:
                            union = chunks1.union(chunks2)
                            weight = len(intersection) / len(union) if union else 0.0
                            if weight > 0.1:
                                self.graph.add_edge(i, j, weight=self._clip_weight(weight))
        
        # 3. Aplica os pesos teóricos (sempre, para garantir a estrutura âncora)
        self._assign_default_weights()
        
        # 4. Define o layout visual
        self.pos = nx.spring_layout(self.graph, seed=self.seed)
        self.node_labels = {self.name_to_node[name]: name for name in self.core_concepts}
        self._setup_anchor_positions()

    def _assign_default_weights(self):
        """Aplica/Sobrescreve os pesos teóricos pré-definidos para os conceitos âncora."""
        for (c1, c2), weight in CONCEPT_WEIGHTS.items():
            if c1 in self.name_to_node and c2 in self.name_to_node:
                u, v = self.name_to_node[c1], self.name_to_node[c2]
                self.graph.add_edge(u, v, weight=self._clip_weight(weight))

    def _get_node_id(self, identifier: Any) -> Optional[int]:
        if isinstance(identifier, int) and 0 <= identifier < self.n_nodes:
            return identifier
        if isinstance(identifier, str):
            if identifier in self.name_to_node:
                return self.name_to_node[identifier]
            try:
                node_id = int(identifier)
                if 0 <= node_id < self.n_nodes:
                    return node_id
            except ValueError:
                pass
        print(f"AVISO: Identificador de nó inválido ou não encontrado: {identifier}")
        return None

    def _setup_anchor_positions(self):
        """Define posições fixas iniciais para as 4 âncoras (se existirem)."""
        if not hasattr(self, "pos"):
            self.pos = {}
        anchor_positions = [(-0.9, 0.9), (0.9, 0.9), (-0.9, -0.9), (0.9, -0.9)]
        for i, name in enumerate(self.core_concepts[:4]):
            nid = self.name_to_node.get(name)
            if nid is not None:
                self.pos[nid] = np.array(anchor_positions[i], dtype=float)

    def _clip_weight(self, w: float, lo: float = -1.0, hi: float = 1.0) -> float:
        return max(lo, min(hi, float(w)))

    def calculate_energy_ising(self) -> float:
        energy = 0.0
        for u, v, data in self.graph.edges(data=True):
            energy += -self.J * data.get('weight', 0.0) * int(self.spins[u]) * int(self.spins[v])
        return float(energy)

    def metropolis_step(self) -> bool:
        if self.n_nodes == 0:
            return False
        i = self.rng.py.randrange(self.n_nodes)
        s_i = int(self.spins[i])
        h_i = sum(self.graph[i][j].get('weight', 0.0) * int(self.spins[j]) for j in self.graph.neighbors(i))
        delta_e = 2.0 * self.J * s_i * h_i

        accept = delta_e < 0
        if not accept and self.temperature > 1e-9:
            p = np.exp(-delta_e / self.temperature)
            accept = self.rng.py.random() < p

        if accept:
            self.spins[i] = -s_i
            return True
        return False

    def force_metaphor(self, node_identifier: Any):
        node_id = self._get_node_id(node_identifier)
        if node_id is not None:
            self.spins[node_id] *= -1
            self.dynamic_change_info = f"Metáfora: inversão em '{self.node_to_name.get(node_id, node_id)}'"

    def add_metonymic_link(self, id1: Any, id2: Any, weight: float):
        """Adiciona uma ligação metonímica (nova aresta) entre conceitos."""
        u, v = self._get_node_id(id1), self._get_node_id(id2)
        if u is not None and v is not None and u != v:
            self.graph.add_edge(u, v, weight=self._clip_weight(weight))
            # marca que o layout precisa ser recalculado
            self._layout_dirty = True
            u_name = self.node_to_name.get(u, f"Nó {u}")
            v_name = self.node_to_name.get(v, f"Nó {v}")
            self.dynamic_change_info = f"Link Metonímico: {u_name} ↔ {v_name} (peso: {weight:.2f})"


    def remove_metonymic_link(self, id1: Any, id2: Any):
        """Remove uma ligação metonímica (aresta)."""
        u, v = self._get_node_id(id1), self._get_node_id(id2)
        if u is not None and v is not None and self.graph.has_edge(u, v):
            self.graph.remove_edge(u, v)
            # marca que o layout precisa ser recalculado
            self._layout_dirty = True
            u_name, v_name = self.node_to_name.get(u, f"Nó {u}"), self.node_to_name.get(v, f"Nó {v}")
            self.dynamic_change_info = f"Link Removido: {u_name} ↔ {v_name}"

    def _random_dynamic_change(self):
        if self.n_nodes == 0:
            return
        i = self.rng.py.randrange(self.n_nodes)
        candidates = [j for j in range(self.n_nodes) if j != i and self.spins[j] != self.spins[i]]
        if not candidates:
            return
        j = self.rng.py.choice(candidates)

        if not self.graph.has_edge(i, j) or self.rng.py.random() < 0.6:
            new_w = self.rng.py.uniform(-0.4, -0.05)
            self.add_metonymic_link(i, j, new_w)
        else:
            self.remove_metonymic_link(i, j)

    def run_simulation_frame(self):
        self.dynamic_change_info = ""
        for _ in range(N_STEPS_PER_FRAME):
            self.metropolis_step()
        if self.rng.py.random() < P_DYNAMIC_EDGE_CHANGE:
            self._random_dynamic_change()
        self.energy_history.append(self.calculate_energy_ising())
        self.step_count += N_STEPS_PER_FRAME

    def set_temperature(self, temp: float):
        self.temperature = max(0.001, float(temp))

    def metrics(self) -> Dict[str, float]:
        energy = float(self.energy_history[-1]) if self.energy_history else 0.0
        n_edges = self.graph.number_of_edges()
        tension = sum(1 for u, v in self.graph.edges() if self.spins[u] != self.spins[v]) / n_edges if n_edges else 0.0
        return {
            "M": float(np.mean(self.spins)) if self.n_nodes else 0.0,
            "E": energy,
            "E/edge": (energy / n_edges) if n_edges else 0.0,
            "tension": tension
        }

    def snapshot(self) -> Dict[str, Any]:
        tensions = []
        for u, v, data in self.graph.edges(data=True):
            if self.spins[u] != self.spins[v]:
                tensions.append((self.node_to_name.get(u, str(u)), self.node_to_name.get(v, str(v)), data.get('weight', 0.0)))
        tensions.sort(key=lambda x: abs(x[2]), reverse=True)

        return {
            "spins": self.spins.tolist(),
            "edges": [(int(u), int(v), float(d['weight'])) for u, v, d in self.graph.edges(data=True)],
            "metrics": self.metrics(),
            "temperature": self.temperature,
            "step_count": self.step_count,
            "tensions": tensions,
            "dynamic_info": self.dynamic_change_info,
            "concept_states": {self.node_to_name.get(i, str(i)): int(self.spins[i]) for i in range(self.n_nodes)}
        }

    def save_state(self, filepath: str):
        """Salva o estado completo da simulação em um arquivo JSON."""
        state = self.snapshot()
        state['config'] = {
            'seed': self.seed,
            'core_concepts': self.core_concepts,
            'n_nodes': self.n_nodes,
            'temperature': self.temperature,
            'J': self.J
        }
        # SALVA também o histórico de energia para consistência ao recarregar
        state['energy_history'] = list(self.energy_history)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
        print(f"Estado da simulação salvo em: {filepath}")

    @classmethod
    def load_state(cls, filepath: str) -> 'LacanianEthicalNetwork':
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        config = data.get('config', {})
        # Criar instância "vazia" sem executar build completo
        instance = object.__new__(cls)
        # preencher campos essenciais
        instance.seed = config.get('seed', 42)
        instance.core_concepts = config.get('core_concepts', CORE_CONCEPTS)
        instance.all_concepts = instance.core_concepts  # fallback
        instance.n_nodes = int(config.get('n_nodes', 0))
        instance.temperature = config.get('temperature', INITIAL_TEMPERATURE)
        instance.J = float(config.get('J', DEFAULT_J))
        instance.rng = RNG(py=random.Random(instance.seed), np=np.random.default_rng(instance.seed))
        instance.graph = nx.Graph()
        # reconstruir nós e arestas
        instance.graph.add_nodes_from(range(instance.n_nodes))
        for u, v, w in data.get('edges', []):
            instance.graph.add_edge(int(u), int(v), weight=float(w))
        # labels e maps
        instance.name_to_node = {str(i): i for i in range(instance.n_nodes)}
        instance.node_to_name = {i: str(i) for i in range(instance.n_nodes)}
        instance.node_labels = {i: instance.node_to_name[i] for i in range(instance.n_nodes)}
        instance.spins = np.array(data.get('spins', [1]*instance.n_nodes))
        instance.step_count = data.get('step_count', 0)
        instance.pos = nx.spring_layout(instance.graph, seed=instance.seed) if instance.graph.number_of_nodes() else {}
        instance._setup_anchor_positions = getattr(cls, "_setup_anchor_positions")
        # energy history
        instance.energy_history = deque(data.get('energy_history', []), maxlen=ENERGY_HISTORY_LENGTH)
        instance.dynamic_change_info = data.get('dynamic_info', "")
        instance.anchor_nodes = {name: instance.name_to_node.get(name, idx) for idx, name in enumerate(instance.core_concepts[:4])}
        print(f"Estado carregado de {filepath}. Rede com {instance.graph.number_of_nodes()} nós e {instance.graph.number_of_edges()} arestas.")
        return instance

    def __str__(self) -> str:
        metrics = self.metrics()
        return (
            f"<LacanianEthicalNetwork (Nós={self.n_nodes}, Arestas={self.graph.number_of_edges()})>\n"
            f"  Temp: {self.temperature:.3f}, Passos: {self.step_count}\n"
            f"  Energia: {metrics['E']:.2f}, Tensão: {metrics['tension']:.3f}, Magnetização: {metrics['M']:.3f}"
        )
