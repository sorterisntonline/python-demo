import numpy as np
import random
import string
from scipy.stats import kendalltau
import matplotlib.pyplot as plt

# not quite actually rank centrality, but works very well
def rank_centrality(comparison_matrix, max_iter=100, tol=1e-8):
    """
    Implements the Rank-Centrality algorithm for pairwise comparisons.
    
    Args:
        comparison_matrix: n x n matrix where entry (i,j) represents number of times i won against j
        max_iter: maximum number of power iterations
        tol: convergence tolerance
    
    Returns:
        scores: normalized ranking scores for each item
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

def get_vote_weight(letter1, letter2):
    """
    Calculate vote weight based on alphabetical distance.
    Returns value between 0-100 where:
    - 0 means letter1 (left) wins completely
    - 100 means letter2 (right) wins completely
    
    The weight is scaled based on the full alphabet range (A-Z),
    only reaching 0 or 100 when comparing A with Z.
    """
    max_dist = ord('Z') - ord('A')  # Maximum possible distance (25)
    dist = abs(ord(letter1) - ord(letter2))
    
    # Base weight starts at 50 (neutral)
    # Scale adjustment based on full alphabet range
    base_weight = 50
    adjustment = (dist / max_dist) * 50  # This will only reach 50 when dist = max_dist
    
    if ord(letter1) < ord(letter2):
        return base_weight - adjustment
    else:
        return base_weight + adjustment


def generate_letter_comparisons(letters):
    """
    Generate pairwise comparisons between letters, ensuring a connected graph.
    Each comparison connects a new letter to one already in the graph.
    
    Args:
        letters: List of letters to compare
    
    Returns:
        comparison_matrix: n x n matrix where entry (i,j) represents number of times i won against j
    """
    n = len(letters)
    letter_to_index = {letter: idx for idx, letter in enumerate(letters)}
    comparison_matrix = np.zeros((n, n))
    
    # Start with first letter as part of the graph
    letters_in_graph = [letters[0]]
    remaining_letters = letters[1:]
    
    # Add each remaining letter by comparing it with one already in the graph
    while remaining_letters:
        # Take next letter to add
        new_letter = remaining_letters.pop(0)
        # Compare with a letter already in graph
        existing_letter = random.choice(letters_in_graph)
        
        idx1, idx2 = letter_to_index[existing_letter], letter_to_index[new_letter]
        weight = get_vote_weight(existing_letter, new_letter)
        
        # Add the weight directly to the appropriate position
        comparison_matrix[idx1][idx2] += 100 - weight  # left wins
        comparison_matrix[idx2][idx1] += weight        # right wins
        
        # Add new letter to graph
        letters_in_graph.append(new_letter)
    
    return comparison_matrix

# exactly what we have in rust right now
def rank_centrality_v2(comparison_matrix, max_iter=10):
    """
    Alternative ranking implementation that works with raw weights directly.
    
    Args:
        comparison_matrix: n x n matrix where entry (i,j) is raw weight (0-100)
        max_iter: number of iterations to run
    
    Returns:
        scores: ranking scores for each item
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

def get_true_ranking(letters):
    """
    Returns the true ranking (alphabetical order) of letters
    """
    return sorted(letters)

def evaluate_all_rankings(num_trials, num_letters):
    """
    Evaluate ranking accuracy for all methods over multiple trials
    """
    test_letters = list(string.ascii_uppercase[:num_letters])
    true_ranking = get_true_ranking(test_letters)
    
    v1_tau_scores = []
    v2_tau_scores = []
    v3_tau_scores = []
    v4_tau_scores = []  # New scores for hybrid
    
    for _ in range(num_trials):
        comparison_matrix = generate_letter_comparisons(test_letters)
        
        # Original methods...
        scores_v1 = rank_centrality(comparison_matrix)
        pred_ranking_v1 = [letter for letter, _ in 
                          sorted(zip(test_letters, scores_v1), key=lambda x: x[1], reverse=True)]
        tau_v1, _ = kendalltau(true_ranking, pred_ranking_v1)
        v1_tau_scores.append(tau_v1)
        
        scores_v2 = rank_centrality_v2(comparison_matrix)
        pred_ranking_v2 = [letter for letter, _ in 
                          reversed(sorted(zip(test_letters, scores_v2), key=lambda x: x[1], reverse=True))]
        tau_v2, _ = kendalltau(true_ranking, pred_ranking_v2)
        v2_tau_scores.append(tau_v2)
        
        scores_v3 = rank_pagerank(comparison_matrix)
        pred_ranking_v3 = [letter for letter, _ in 
                          sorted(zip(test_letters, scores_v3), key=lambda x: x[1], reverse=True)]
        tau_v3, _ = kendalltau(true_ranking, pred_ranking_v3)
        v3_tau_scores.append(tau_v3)
        
        # New hybrid method
        scores_v4 = rank_hybrid(comparison_matrix)
        pred_ranking_v4 = [letter for letter, _ in 
                          sorted(zip(test_letters, scores_v4), key=lambda x: x[1], reverse=True)]
        tau_v4, _ = kendalltau(true_ranking, pred_ranking_v4)
        v4_tau_scores.append(tau_v4)
    
    return v1_tau_scores, v2_tau_scores, v3_tau_scores, v4_tau_scores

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
        scores: ranking scores for each item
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
        scores: ranking scores for each item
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

if __name__ == "__main__":
    letter_counts = range(3, 27)
    v1_means, v2_means, v3_means, v4_means = [], [], [], []
    v1_stds, v2_stds, v3_stds, v4_stds = [], [], [], []
    
    for num_letters in letter_counts:
        v1_scores, v2_scores, v3_scores, v4_scores = evaluate_all_rankings(
            num_trials=100, num_letters=num_letters)
        
        # Calculate means and standard deviations
        v1_means.append(np.mean(v1_scores))
        v2_means.append(np.mean(v2_scores))
        v3_means.append(np.mean(v3_scores))
        v4_means.append(np.mean(v4_scores))
        v1_stds.append(np.std(v1_scores))
        v2_stds.append(np.std(v2_scores))
        v3_stds.append(np.std(v3_scores))
        v4_stds.append(np.std(v4_scores))
        
        print(f"Letters: {num_letters}, V1: {v1_means[-1]:.4f}, "
              f"V2: {v2_means[-1]:.4f}, V3: {v3_means[-1]:.4f}, "
              f"V4: {v4_means[-1]:.4f}")
    
    # Update plot
    plt.figure(figsize=(10, 6))
    
    plt.plot(letter_counts, v1_means, 'b-', label='Rank Centrality V1')
    plt.fill_between(letter_counts, 
                     np.array(v1_means) - np.array(v1_stds), 
                     np.array(v1_means) + np.array(v1_stds), 
                     alpha=0.2, color='b')
    
    plt.plot(letter_counts, v2_means, 'r-', label='Rank Centrality V2')
    plt.fill_between(letter_counts, 
                     np.array(v2_means) - np.array(v2_stds), 
                     np.array(v2_means) + np.array(v2_stds), 
                     alpha=0.2, color='r')
    
    plt.plot(letter_counts, v3_means, 'g-', label='PageRank')
    plt.fill_between(letter_counts, 
                     np.array(v3_means) - np.array(v3_stds), 
                     np.array(v3_means) + np.array(v3_stds), 
                     alpha=0.2, color='g')
    
    plt.plot(letter_counts, v4_means, 'm-', label='Hybrid')
    plt.fill_between(letter_counts, 
                     np.array(v4_means) - np.array(v4_stds), 
                     np.array(v4_means) + np.array(v4_stds), 
                     alpha=0.2, color='m')
    
    plt.xlabel('Number of Letters')
    plt.ylabel('Kendall\'s Tau Score')
    plt.title('Ranking Algorithm Comparison')
    plt.legend()
    plt.grid(True)
    plt.show()

