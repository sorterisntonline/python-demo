import numpy as np
import random
import string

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
    - 0 means letter1 (left) wins completely (only when letter1='A' and letter2='Z')
    - 100 means letter2 (right) wins completely (only when letter1='Z' and letter2='A')
    
    The weight is scaled based on the full alphabet range (A-Z),
    reaching 0 or 100 only when comparing A with Z.
    """
    # Get absolute positions in alphabet (0-25)
    pos1 = ord(letter1) - ord('A')
    pos2 = ord(letter2) - ord('A')
    
    # Calculate distance and direction
    dist = abs(pos1 - pos2)
    max_dist = ord('Z') - ord('A')  # 25
    
    # Calculate weight: 50 ± (dist/max_dist * 50)
    # This ensures only A vs Z gets 0 or 100
    weight = 50 + (dist / max_dist * 50) * (-1 if pos1 < pos2 else 1)
    
    return weight


def generate_letter_comparisons(letters, num_comparisons=100):
    """
    Generate pairwise comparisons between letters, ensuring a connected graph.
    Each comparison connects a new letter to one already in the graph.
    
    Args:
        letters: List of letters to compare
        num_comparisons: Number of random comparisons to generate
    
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

def rank_letters(letters):
    """
    Rank a list of letters using pairwise comparisons and rank centrality.
    
    Args:
        letters: List of letters to rank
    
    Returns:
        ranked_letters: List of (letter, score) tuples sorted by score
    """
    # Generate comparison matrix
    comparison_matrix = generate_letter_comparisons(letters)
    
    # Get ranking scores using rank centrality
    scores = rank_centrality(comparison_matrix)
    
    # Create letter-score pairs and sort
    letter_scores = list(zip(letters, scores))
    ranked_letters = sorted(letter_scores, key=lambda x: x[1], reverse=True)
    
    return ranked_letters

# Example usage
if __name__ == "__main__":
    # Test all letter combinations from 2 to 26 letters
    for num_letters in range(2, 27):
        print(f"\nTesting {num_letters} letters:")
        test_letters = list(string.ascii_uppercase[:num_letters])
        
        # Test with n-1 votes where n is number of letters
        num_votes = num_letters - 1
        print(f"With {num_votes} votes:")
        comparison_matrix = generate_letter_comparisons(test_letters, num_comparisons=num_votes)
        scores = rank_centrality(comparison_matrix)
        
        # Create letter-score pairs and sort
        letter_scores = list(zip(test_letters, scores))
        ranked_letters = sorted(letter_scores, key=lambda x: x[1], reverse=True)
        
        # Print results
        for letter, score in ranked_letters:
            print(f"{letter}: {score:.4f}")

