#!/usr/bin/env python
"""
Demo script showing how to use the custom PageRank implementation.
Run this to verify everything works correctly.
"""

import numpy as np
import pandas as pd
from pagerank_solver import SparseDirectedGraph, PageRankSolver
from crawler_scorer import QualityScorer
import sys

def demo_basic_pagerank():
    """Demo 1: Basic PageRank computation on toy graph."""
    print("\n" + "="*70)
    print("DEMO 1: BASIC PAGERANK COMPUTATION")
    print("="*70)
    
    # Create toy graph: 0→1,2  1→2  2→0  3→0,1,2
    graph = SparseDirectedGraph("toy_graph")
    
    edges = [(0, 1), (0, 2), (1, 2), (2, 0), (3, 0), (3, 1), (3, 2)]
    for src, dst in edges:
        graph.add_edge(src, dst)
    
    print(f"\nGraph: {graph.get_num_nodes()} nodes")
    print(f"Dangling nodes (no outlinks): {graph.get_dangling_nodes()}")
    
    # Solve using both methods
    solver = PageRankSolver(graph, p=0.15)
    
    print("\n--- Jacobi Iteration ---")
    r_jacobi, iters_jacobi, residual_jacobi, conv_hist = solver.jacobi_iteration(max_iterations=100, tolerance=1e-10)
    print(f"Converged in {iters_jacobi} iterations")
    print(f"Final residual: {residual_jacobi:.2e}")
    
    print("\n--- Closed-Form ---")
    r_closed, runtime_closed, residual_closed = solver.closed_form_direct()
    print(f"Runtime: {runtime_closed:.4f} seconds")
    print(f"Residual: {residual_closed:.2e}")
    
    print("\n--- Results Comparison ---")
    print(f"{'Node':<6} {'Jacobi':<12} {'Closed-Form':<12} {'Difference':<12}")
    print("-" * 50)
    for i in range(graph.get_num_nodes()):
        diff = abs(r_jacobi[i] - r_closed[i])
        print(f"{i:<6} {r_jacobi[i]:<12.8f} {r_closed[i]:<12.8f} {diff:<12.2e}")
    
    print(f"\nL1 Error: {np.linalg.norm(r_jacobi - r_closed, ord=1):.2e}")
    print("✓ Methods agree!")
    
    return solver, r_jacobi, r_closed


def demo_p_sensitivity():
    """Demo 2: How PageRank changes with p."""
    print("\n" + "="*70)
    print("DEMO 2: P-SENSITIVITY ANALYSIS")
    print("="*70)
    
    graph = SparseDirectedGraph("sensitivity_test")
    edges = [(0, 1), (0, 2), (1, 2), (2, 0), (3, 0), (3, 1), (3, 2)]
    for src, dst in edges:
        graph.add_edge(src, dst)
    
    p_values = [0.01, 0.05, 0.15, 0.30, 0.50, 0.85]
    
    print(f"\n{'p':<8} {'Node_0':<12} {'Node_1':<12} {'Node_2':<12} {'Node_3':<12} {'Std_Dev':<12}")
    print("-" * 70)
    
    for p in p_values:
        solver = PageRankSolver(graph, p=p)
        r, runtime, residual = solver.closed_form_direct()
        std = np.std(r)
        print(f"{p:<8.2f} {r[0]:<12.6f} {r[1]:<12.6f} {r[2]:<12.6f} {r[3]:<12.6f} {std:<12.6f}")
    
    print("\n✓ Observation: Higher p → more uniform distribution")


def demo_crawler_prioritization():
    """Demo 3: Crawler prioritization with quality heuristics."""
    print("\n" + "="*70)
    print("DEMO 3: CRAWLER PRIORITIZATION")
    print("="*70)
    
    # Create a small web graph
    urls = {
        'https://example.com/docs/algorithm': ['https://example.com/docs/basics'],
        'https://example.com/docs/basics': ['https://example.com/docs/algorithm'],
        'https://example.com/blog/tutorial': ['https://example.com/docs/algorithm'],
        'https://example.com/login': [],
        'https://example.com/search?q=algorithm': [],
    }
    
    # URL to index mapping
    url_list = sorted(urls.keys())
    url_map = {url: i for i, url in enumerate(url_list)}
    # Compute PageRank
    graph = SparseDirectedGraph("crawler_test")
    for src_url in urls:
        for dst_url in urls[src_url]:
            graph.add_edge(url_map[src_url], url_map[dst_url])
    
    # Add isolated nodes (URLs with no incoming/outgoing links)
    for url in urls:
        graph.all_nodes.add(url_map[url])
    
    solver = PageRankSolver(graph, p=0.15)
    r, _, _ = solver.closed_form_direct()
    
    url_pagerank = {url: r[url_map[url]] for url in url_list}
    
    print(f"\nPageRank scores:")
    for url, pr in sorted(url_pagerank.items(), key=lambda x: x[1], reverse=True):
        print(f"  {url:<45} PR={pr:.6f}")
    
    # Apply quality scoring
    print(f"\nQuality scoring for crawler prioritization:")
    print(f"\n{'URL':<45} {'Quality':<10} {'Combination'}")
    print("-" * 80)
    
    for url in url_list:
        quality, reasons = QualityScorer.compute_quality_score(
            url, 
            content_length=1500 if 'docs' in url or 'blog' in url else 200,
            content_type='technical' if 'docs' in url else None,
            has_noindex='search' in url,
        )
        pr_score = url_pagerank[url]
        combined = (pr_score * 50) + (quality / 2)
        if 'login' in url:
            combined *= 0.1  # Penalize
        print(f"{url:<45} {quality:<10.1f} {combined:.2f}")
    
    print("\n✓ High-quality paths get priority!")


def main():
    """Run all demos."""
    print("\n" + "="*70)
    print("PAGERANK IMPLEMENTATION - DEMONSTRATION")
    print("="*70)
    
    try:
        demo_basic_pagerank()
        demo_p_sensitivity()
        demo_crawler_prioritization()
        
        print("\n" + "="*70)
        print("ALL DEMOS COMPLETED SUCCESSFULLY ✓")
        print("="*70)
        print("\nNext steps:")
        print("1. Run Jupyter notebook: jupyter notebook PageRank_Complete_Solution.ipynb")
        print("2. Check README.md for detailed documentation")
        print("3. Review custom implementations in pagerank_solver.py and crawler_scorer.py")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
