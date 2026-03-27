"""
Alternative PageRank Implementation using Jacobi Iteration and Sparse Graph Representation.
By: Independent Implementation for Assignment
"""

from typing import Tuple, Dict, List, Optional
import numpy as np
from collections import defaultdict
import time


class SparseDirectedGraph:
    """Graph representation using adjacency list (memory-efficient alternative)."""
    
    def __init__(self, name: str = "graph"):
        self.name = name
        self.adjacency_in = defaultdict(list)  # node -> list of in-neighbors
        self.adjacency_out = defaultdict(list)  # node -> list of out-neighbors
        self.out_degree = defaultdict(int)
        self.in_degree = defaultdict(int)
        self.all_nodes = set()
        
    def add_edge(self, src: int, dst: int):
        """Add directed edge from src to dst."""
        self.adjacency_out[src].append(dst)
        self.adjacency_in[dst].append(src)
        self.out_degree[src] += 1
        self.in_degree[dst] += 1
        self.all_nodes.add(src)
        self.all_nodes.add(dst)
    
    def get_num_nodes(self) -> int:
        return len(self.all_nodes)
    
    def get_dangling_nodes(self) -> set:
        """Nodes with no outgoing edges."""
        return {node for node in self.all_nodes if self.out_degree[node] == 0}


class PageRankSolver:
    """PageRank solver using different numerical methods."""
    
    def __init__(self, graph: SparseDirectedGraph, p: float = 0.15):
        """
        Args:
            graph: SparseDirectedGraph instance
            p: Teleportation probability
        """
        self.graph = graph
        self.p = p
        self.alpha = 1.0 - p  # Link-following probability
        self.n = graph.get_num_nodes()
        self.node_list = sorted(graph.all_nodes)
        self.node_to_idx = {node: idx for idx, node in enumerate(self.node_list)}
        
    def _handle_dangling_nodes(self) -> np.ndarray:
        """Return dangling node mask."""
        dangling = np.zeros(self.n)
        for node in self.graph.get_dangling_nodes():
            dangling[self.node_to_idx[node]] = 1
        return dangling
    
    def jacobi_iteration(
        self,
        max_iterations: int = 100,
        tolerance: float = 1e-10,
    ) -> Tuple[np.ndarray, int, float, List[float]]:
        """
        Solve PageRank using Jacobi iteration (different from power iteration).
        
        Jacobi: treat diagonal and off-diagonal separately.
        More memory efficient than power iteration for sparse graphs.
        """
        start_time = time.perf_counter()
        
        # Initialize: uniform distribution
        r = np.ones(self.n) / self.n
        r_old = r.copy()
        dangling = self._handle_dangling_nodes()
        convergence_history = []
        
        for iteration in range(max_iterations):
            r_new = np.zeros(self.n)
            
            # For each node j, compute new PageRank
            for j in range(self.n):
                node_j = self.node_list[j]
                
                # Sum contributions from in-neighbors
                for node_i in self.graph.adjacency_in[node_j]:
                    i = self.node_to_idx[node_i]
                    out_deg = self.graph.out_degree[node_i]
                    if out_deg > 0:
                        r_new[j] += self.alpha * r_old[i] / out_deg
                
                # Add dangling node contribution (evenly distributed)
                dangling_sum = np.dot(dangling, r_old)
                r_new[j] += self.alpha * dangling_sum / self.n
                
                # Add teleportation
                r_new[j] += self.p / self.n
            
            # Normalize
            r_new = r_new / np.sum(r_new)
            
            # Check convergence
            residual = np.linalg.norm(r_new - r_old, ord=1)
            convergence_history.append(residual)
            
            if residual < tolerance:
                runtime = time.perf_counter() - start_time
                return r_new, iteration + 1, residual, convergence_history
            
            r_old = r_new
        
        runtime = time.perf_counter() - start_time
        return r_old, max_iterations, convergence_history[-1], convergence_history
    
    def closed_form_direct(self) -> Tuple[np.ndarray, float, float]:
        """
        Solve PageRank analytically using direct matrix equation:
        (I - (1-p)S)r = pv
        
        Where S is the stochastic transition matrix.
        """
        start_time = time.perf_counter()
        
        # Build dense stochastic matrix S (transition matrix)
        S = np.zeros((self.n, self.n))
        dangling = self._handle_dangling_nodes()
        
        for i in range(self.n):
            node_i = self.node_list[i]
            out_deg = self.graph.out_degree[node_i]
            
            for j in self.graph.adjacency_out[node_i]:
                j_idx = self.node_to_idx[j]
                S[j_idx, i] = 1.0 / out_deg
            
            # Dangling nodes contribute uniformly
            if dangling[i]:
                S[:, i] = 1.0 / self.n
        
        # Teleportation vector (uniform)
        v = np.ones(self.n) / self.n
        
        # Solve: (I - (1-p)S)r = pv
        A = np.eye(self.n) - self.alpha * S
        b = self.p * v
        
        try:
            r = np.linalg.solve(A, b)
            r = np.maximum(r, 0.0)  # Ensure non-negative
            r = r / np.sum(r)  # Normalize
            residual = np.linalg.norm(A @ r - b, ord=1)
        except np.linalg.LinAlgError:
            # Fallback if singular
            r = np.ones(self.n) / self.n
            residual = np.inf
        
        runtime = time.perf_counter() - start_time
        return r, runtime, residual
    
    def get_top_k(self, scores: np.ndarray, k: int) -> List[Tuple[int, float]]:
        """Return top-k nodes by score."""
        top_indices = np.argsort(-scores)[:k]
        return [(self.node_list[i], float(scores[i])) for i in top_indices]
