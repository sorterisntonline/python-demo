import numpy as np

# not quite actually rank centrality, but works very well
def rank_centrality(comparison_matrix, max_iter=100, tol=1e-8):
    """
    Implements the Rank-Centrality algorithm for pairwise comparisons.
    
    Args:
        comparison_matrix: n x n matrix where entry (i,j) represents number of times i won against j
        max_iter: maximum number of power iterations
        tol: convergence tolerance
    
    Returns:
        scores: list of normalized ranking scores (elo) for each item indexed by place in alphabet
    """
    n = len(comparison_matrix)
    # Calculate d_max: maximum number of comparisons for any item
    d_max = 0
    for i in range(n):
        d_i = sum(comparison_matrix[i][j] + comparison_matrix[j][i] for j in range(n) if i != j)
        d_max = max(d_max, d_i)
    
    # Create probability transition matrix
    P = np.zeros((n, n))
    
    for i in range(n):
        for j in range(n):
            if i != j:
                # Direct implementation of P[i,j] = (1/dmax)A[i,j]
                P[i][j] = comparison_matrix[i][j] / d_max
            else:
                # P[i,i] = 1 - (1/dmax)∑(k!=i)A[k,i]
                P[i][i] = 1 - sum(comparison_matrix[k][i] for k in range(n) if k != i) / d_max
    
    # Initialize score vector
    scores = np.ones(n) / n
    prev_scores = scores.copy()
    
    # Power iteration
    for _ in range(max_iter):
        scores = P @ scores
        scores = scores / np.sum(scores)  # Normalize
        
        # Check convergence
        if np.max(np.abs(scores - prev_scores)) < tol:
            break
            
        prev_scores = scores.copy()
    
    return scores


# exactly what we have in rust right now
def rank_centrality_v2(comparison_matrix, max_iter=100):
    """
    Alternative ranking implementation that works with raw weights directly.
    
    Args:
        comparison_matrix: n x n matrix where entry (i,j) is raw weight (0-100)
        max_iter: number of iterations to run
    
    Returns:
        scores: list of ranking scores (elo) for each item indexed by place in alphabet
    """
    n = len(comparison_matrix)
    
    # Calculate out-degrees and max_out_degree
    out_degs = np.sum(comparison_matrix, axis=1)
    max_out_deg = np.max(out_degs)
    
    # Initialize scores
    scores = np.ones(n, dtype=np.float32)
    
    # Perform iterations
    for _ in range(max_iter):
        new_scores = np.zeros(n, dtype=np.float32)
        
        for i in range(n):
            out_degree = out_degs[i]
            self_loop = max_out_deg - out_degree
            total_deg = max_out_deg
            
            current_score = scores[i]
            
            # Distribute score to neighbors
            for j in range(n):
                w_ij = comparison_matrix[i, j]
                if j == i or w_ij == 0:
                    continue
                new_scores[j] += current_score * (w_ij / total_deg)
            
            # Self-loop: keep some score
            new_scores[i] += current_score * (self_loop / total_deg)
        
        scores = new_scores
    
    return scores

# pagreank idea that claude had
def rank_pagerank(comparison_matrix, damping=0.85, max_iter=100, tol=1e-8):
    """
    PageRank-inspired ranking algorithm that uses weighted edges.
    
    Args:
        comparison_matrix: n x n matrix where entry (i,j) represents weight (0-100)
        damping: damping factor (typically 0.85)
        max_iter: maximum iterations
        tol: convergence tolerance
    
    Returns:
        scores: list of ranking scores (elo) for each item indexed by place in alphabet
    """
    n = len(comparison_matrix)
    
    # Normalize the matrix by column sums
    col_sums = comparison_matrix.sum(axis=0)
    col_sums[col_sums == 0] = 1  # Avoid division by zero
    M = comparison_matrix / col_sums[np.newaxis, :]
    
    # Initialize scores
    scores = np.ones(n) / n
    
    for _ in range(max_iter):
        prev_scores = scores.copy()
        
        # PageRank calculation with damping factor
        scores = (1 - damping) / n + damping * M @ scores
        
        # Check convergence
        if np.max(np.abs(scores - prev_scores)) < tol:
            break
    
    return scores

# another attempt at an idea that claude had
def rank_hybrid(comparison_matrix, alpha=0.5, damping=0.85, max_iter=100, tol=1e-8):
    """
    Hybrid ranking algorithm that combines direct pairwise comparisons with PageRank's global influence.
    
    Args:
        comparison_matrix: n x n matrix where entry (i,j) represents weight (0-100)
        alpha: weight between direct comparisons (0) and PageRank scores (1)
        damping: damping factor for PageRank component
        max_iter: maximum iterations
        tol: convergence tolerance
    
    Returns:
        scores: list of ranking scores (elo) for each item indexed by place in alphabet
    """
    n = len(comparison_matrix)
    
    # Direct comparison component
    direct_scores = np.sum(comparison_matrix, axis=1)
    direct_scores = direct_scores / np.sum(direct_scores)  # Normalize
    
    # PageRank component
    col_sums = comparison_matrix.sum(axis=0)
    col_sums[col_sums == 0] = 1  # Avoid division by zero
    M = comparison_matrix / col_sums[np.newaxis, :]
    
    # Initialize scores
    scores = np.ones(n) / n
    
    # Iterative refinement
    for _ in range(max_iter):
        prev_scores = scores.copy()
        
        # PageRank update
        pr_scores = (1 - damping) / n + damping * M @ scores
        
        # Combine both components
        scores = (1 - alpha) * direct_scores + alpha * pr_scores
        scores = scores / np.sum(scores)  # Normalize
        
        # Check convergence
        if np.max(np.abs(scores - prev_scores)) < tol:
            break
    
    return scores
