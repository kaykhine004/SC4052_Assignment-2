# SC4052 Cloud Computing - Submission Guide

Student: Chaw Kay Khine

This folder contains the submission files for the PageRank assignment. The main solution is presented as a report-style Jupyter notebook, with supporting Python modules for the PageRank solver and the AI crawler heuristic.

## Files Included

- `PageRank_Complete_Solution.ipynb`
  - Main report 
- `pagerank_solver.py`
  - Core PageRank implementation
- `crawler_scorer.py`
  - AI crawler prioritization heuristic
- `demo.py`
  - Small console demonstration
- `report.tex`
  - Overleaf-style LaTeX report
- `outputs/`
  - Generated figures used in the notebook/report

## Requirements

Install the required Python packages from the project root:

```bash
pip install -r ../requirements.txt
```

If running from inside `my_solution/`, use:

```bash
pip install numpy scipy pandas matplotlib seaborn pytest
```

## How To Run

### Option 1: Run the Full Report Notebook

This is the recommended way to evaluate the submission.

```bash
cd my_solution
jupyter notebook PageRank_Complete_Solution.ipynb
```

Then run the notebook from top to bottom, cell by cell.

### Option 2: Run the Quick Demo

```bash
cd my_solution
python demo.py
```

This produces a shorter console demonstration of:

- closed-form PageRank computation
- Jacobi-based PageRank computation
- method comparison
- `p`-sensitivity analysis
- crawler prioritization example

### Option 3: Compile the LaTeX Report

If using Overleaf or a local LaTeX installation, compile:

- `report.tex`

Make sure the `outputs/` folder is uploaded together with the `.tex` file so the figures can be included.

## Expected Outcome

When the notebook is run successfully, the expected outcomes are:

1. A derivation of PageRank in closed form using the Google matrix and teleportation probability `p`.
2. A toy example showing the transition matrix and the resulting PageRank scores.
3. A `p`-sensitivity analysis demonstrating:
   - low `p`: graph structure dominates
   - high `p`: scores move toward a uniform distribution
4. A numerical comparison showing that the iterative Jacobi method and the closed-form method agree to machine precision.
5. A crawler-ranking experiment that returns the top URLs to crawl first using:
   - PageRank authority
   - content-quality signals
   - crawl-permission checks
6. Generated figures in `outputs/` including:
   - `p_sensitivity.png`
   - `method_comparison.png`
   - `crawler_prioritization.png`
   - `heuristic_proof.png`
   - `heuristic_comparison.png`

## Expected Interpretation of Results

- The closed-form derivation should show:
  - `r = (I - (1-p)S)^(-1) p v`
- The method-comparison section should show extremely small differences between the two solvers, typically around machine precision.
- The crawler experiment should show that technical/documentation-style pages are prioritized over low-value pages such as login or search pages.
- Pages that do not permit crawling should be heavily demoted in the final ranking.

## Recommended Marking Order

1. Open `PageRank_Complete_Solution.ipynb`
2. Run the notebook from top to bottom
3. Inspect `pagerank_solver.py` and `crawler_scorer.py` if code details are needed
4. Optionally run `demo.py` for a quick console check
5. Optionally review `report.tex` for the report-style write-up
