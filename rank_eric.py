#!/usr/bin/env python3
import numpy as np
import scipy, random, itertools, sys

def rank_flow(A, tol=1e-8, max_iters=100000):
    """
    A "weighted rank centrality" approach that:
      1) Respects the fraction of i->j vs j->i so that cycles don't explode.
      2) Weights each matchup by its total number of votes so that large vote
         counts carry more influence than tiny ones.

    A is an n x n matrix, where A[i, j] is the (raw) number of times i beat j.
    """
    n = A.shape[0]
    
    # ------------------------------------------------------------------
    # 1) Build W[i, j] that respects the fraction AND the total weight.
    #    A simple approach is just W[i, j] = A[i, j].
    #    Or, to be more explicit,   W[i,j] = (A[i,j] + A[j,i]) * [A[i,j] / (A[i,j] + A[j,i])]
    #    which equals A[i,j] anyway. But we keep the logic clear in code:
    # ------------------------------------------------------------------
    W = np.zeros_like(A, dtype=float)
    for i, j in itertools.product(range(n), range(n)):
        if i == j:
            continue
        total_ij = A[i,j] + A[j,i]
        # If no comparisons, skip. If total_ij=0, W[i,j] remains 0
        if total_ij > 0:
            frac_ij = A[i,j] / total_ij   # "probability" i beats j
            W[i,j] = total_ij * frac_ij   # effectively = A[i,j]
    
    # ------------------------------------------------------------------
    # 2) Construct transition matrix P from W
    #    We do row-scaling the same way standard rank_centrality does.
    #    Let row i sum = sum_{k != i} W[i, k]. We pick a global max row-sum
    #    so that 1 - sum_{k != i}(W[i,k]/w_max) stays >= 0 on the diagonal.
    # ------------------------------------------------------------------
    w_max = max(
        sum(W[i, k] for k in range(n) if k != i)
        for i in range(n)
    )
    if w_max <= 1e-12:
        # Edge case: no comparisons at all
        return np.ones(n) / n

    P = W / w_max
    # Add diagonal entries to ensure each row sums to 1
    for i in range(n):
        row_sum_off_diag = np.sum(P[i, :]) - P[i, i]
        P[i, i] = 1.0 - row_sum_off_diag

    # ------------------------------------------------------------------
    # 3) Power iteration to find stationary distribution
    # ------------------------------------------------------------------
    prev_scores = np.ones(n) / n
    for iteration in range(max_iters):
        scores = prev_scores @ P
        if np.sum(np.abs(scores - prev_scores)) < tol:
            break
        prev_scores = scores

    global total_iters_flow
    total_iters_flow += iteration + 1
    return scores

def rank_tommy(comparison_matrix, tol=1e-8, max_iter=100000):
    """
    Alternative ranking implementation that works with raw weights directly.
    
    Args:
        comparison_matrix: n x n matrix where entry (i,j) is raw weight (0-100)
        tol: iteration stops when sum(abs(scores - prev_scores)) < tol
        max_iter: maximum number of iterations to run
    
    Returns:
        scores: list of ranking scores (elo) for each item indexed by place in alphabet
    """
    n = len(comparison_matrix)
    
    # Calculate out-degrees and max_out_degree
    out_degs = np.sum(comparison_matrix, axis=1)
    max_out_deg = np.max(out_degs)
    
    # Initialize scores
    prev_scores = np.ones(n, dtype=np.float32)
    
    # Perform iterations
    for iter in range(max_iter):
        new_scores = np.zeros(n, dtype=np.float32)
        
        for i in range(n):
            out_degree = out_degs[i]
            self_loop = max_out_deg - out_degree
            total_deg = max_out_deg
            
            current_score = prev_scores[i]
            
            # Distribute score to neighbors
            for j in range(n):
                w_ij = comparison_matrix[i, j]
                if j == i or w_ij == 0:
                    continue
                new_scores[j] += current_score * (w_ij / total_deg)
            
            # Self-loop: keep some score
            new_scores[i] += current_score * (self_loop / total_deg)
        
        if np.sum(np.abs(new_scores - prev_scores)) < tol:
            break
            
        prev_scores = new_scores
    
    global total_iters_tommy
    total_iters_tommy += iter + 1
    return prev_scores

def rank_elo(comparison_matrix, K=32):
    """
    Implements traditional ELO ranking for pairwise comparisons.
    
    Args:
        comparison_matrix: n x n matrix where entry (i,j) is raw weight
        K: ELO K-factor that determines how quickly ratings change
    
    Returns:
        scores: list of ELO ratings for each item
    """
    n = len(comparison_matrix)
    scores = np.ones(n) * 1500  # Initialize all ratings to 1500
    
    # Process each comparison
    for i in range(n):
        for j in range(n):
            if i >= j or comparison_matrix[i,j] + comparison_matrix[j,i] == 0:
                continue
                
            # Calculate expected scores
            diff = scores[i] - scores[j]
            expected_i = 1 / (1 + 10 ** (-diff/400))
            expected_j = 1 - expected_i
            
            # Calculate actual scores from comparison matrix
            total_games = comparison_matrix[i,j] + comparison_matrix[j,i]
            actual_i = comparison_matrix[i,j] / total_games
            actual_j = comparison_matrix[j,i] / total_games
            
            # Update ratings
            scores[i] += K * (actual_i - expected_i)
            scores[j] += K * (actual_j - expected_j)
    
    return scores

# For analysis purposes we track the number of iterations until convergence.
global total_iters_centrality, total_iters_tommy, total_iters_flow
total_iters_centrality = 0
total_iters_tommy = 0
total_iters_flow = 0

def rank_centrality(A, tol=1e-8, max_iters=100000):
    """
    Implements the rank centrality algorithm for pairwise comparisons.  The
    argument "A" is an n x n matrix such that A_ij / (A_ij + A_ji) represents
    the probability that item j is preferred to item i.  For example in a
    tournament, A_ij could be the number of times that player j beat player i.
    The matrix may be sparse (i.e. some (i,j) pairs may have no comparisons)
    but the graph induced by non-zero arcs must be fully connected.
    
    Returns a vector "scores" of length n such that scores[i] is proportional
    to the global preference for item i.  Its entries sum approximately to 1,
    i.e. it is a probability distribution over the n items.

    tol: iteration stops when sum(abs(scores - prev_scores)) < tol
    max_iters: the algorithm also stops after this many iterations
    """
    # Compute a normalized matrix W such that the probabilities for each (i, j)
    # pair sum to 1.
    n = A.shape[0]
    W = np.zeros((n, n))
    for (i, j) in itertools.product(range(n), range(n)):
        if A[i, j]: W[i, j] = A[i, j] / (A[i, j] + A[j, i])
    
    # Compute a transition matrix P whose non-diagonal entries are proportional
    # to W but where every row sums to exactly 1.  To do this, we first compute
    # the maximum sum of any row of W excluding the diagonal entry.
    w_max = max(sum(W[i, j] for j in range(n) if j != i) for i in range(n))

    # Now define the transition matrix P by dividing all non-diagonal entries
    # by w_max and setting the diagonal entry to one minus the sum of the
    # non-diagonal entries.  Note that w_max has been chosen to make the
    # diagonal entries as small as possible while ensuring that no value is
    # negative.  This maximizes the convergence rate in the loop below.
    P = W / w_max
    for i in range(n):
        P[i, i] = 1 - sum(P[i, k] for k in range(n) if k != i)

    # If n is large enough, it is more efficient in the loop below to use
    # a sparse representation for the matrix P.
    if n >= 250: P = scipy.sparse.csr_array(P)
    
    # Finally, compute the stationary distribution of the Markov chain defined
    # by the transition matrix P.  We start with an arbitrary distribution
    # "scores" and iterate by applying the transition matrix repeatedly.
    prev_scores = np.ones(n) / n
    for iter in range(max_iters):
        scores = prev_scores @ P
        if np.sum(np.abs(scores - prev_scores)) < tol: break
        prev_scores = scores

    global total_iters_centrality
    total_iters_centrality += iter + 1
    return scores

def add_comparison(i, j, A):
    """
    Adds a comparison between nodes i and j to the comparison matrix A by
    updating the weights A_ij and A_ji approriately.
    
    Nodes are preferred in proportion to their numerical value plus one.  So
    for example, node 4 is preferred to node 6 with probability 5/(5+7)
    whereas node 6 is preferred to node 4 with probability 7/(7+5).
    """
    # Weight nodes according to the node value plus one.  Zero node weights
    # should be avoided since arcs to such nodes will never be followed in a
    # random walk and hence do not contribute towards the graph connectivity.
    w = (j + 1) / (i + j + 2)
    A[i, j] += w
    A[j, i] += 1 - w

def make_comparison_matrix(n, extra_comparisons=0):
    """
    Generates a comparison matrix containing n - 1 random comparisons that
    form a spanning tree (thus ensuring graph connectivity), plus an additional
    "extra_comparisons" random comparisons.  A given pair of nodes may be
    compared more than once, in which case the comparison data is summed.
    
    Returns an n x n matrix "A" where A_ij / (A_ij + A_ji) represents the
    fraction of times that node i was preferred to node j
    """
    # First build a random spanning tree.
    result = np.zeros((n, n))
    perm = random.sample(range(n), n)
    for k in range(1, n):
        i = random.choice(perm[:k])
        j = perm[k]
        add_comparison(i, j, result)

    # Then add any extra comparisons requested.
    for _ in range(extra_comparisons):
        i = random.randrange(n)
        j = (i + 1 + random.randrange(n - 1)) % n
        add_comparison(i, j, result)

    return result

def print_comparison_results(custom_matrix):
    """Helper function to print results from all ranking methods"""
    scores_centrality = rank_centrality(custom_matrix)
    scores_tommy = rank_tommy(custom_matrix)
    scores_flow = rank_flow(custom_matrix)
    scores_elo = rank_elo(custom_matrix)
    
    print("\nResults:")
    print("Item: Centrality Score | Tommy Score | Flow Score | ELO Score")
    print("-" * 80)
    items = ['A', 'B', 'C']
    for i in range(3):
        print(f'{items[i]}: {scores_centrality[i]*3:.4f} | {scores_tommy[i]:.4f} | {scores_flow[i] * 3:.4f} | {scores_elo[i]:.1f}')

def run_test(n, extra_comparisons):
    # Generate comparison matrix once to use for all methods
    comparison_matrix = make_comparison_matrix(n, extra_comparisons)
    
    # Get rankings from all methods
    scores_centrality = rank_centrality(comparison_matrix)
    scores_tommy = rank_tommy(comparison_matrix)
    scores_flow = rank_flow(comparison_matrix)
    scores_elo = rank_elo(comparison_matrix)
    
    # True ranking is just the indices in reverse order (n-1 should be highest ranked)
    true_ranking = np.arange(n)[::-1]
    
    # Calculate Kendall Tau correlation with true ranking
    tau_centrality, p_centrality = scipy.stats.kendalltau(scores_centrality, true_ranking)
    tau_tommy, p_tommy = scipy.stats.kendalltau(scores_tommy, true_ranking)
    tau_flow, p_flow = scipy.stats.kendalltau(scores_flow, true_ranking)
    tau_elo, p_elo = scipy.stats.kendalltau(scores_elo, true_ranking)
    
    print("Comparing rankings (Centrality vs Tommy vs Flow vs ELO):")
    print("Index: Centrality Score | Tommy Score | Flow Score | ELO Score")
    print("-" * 90)
    
    # Sort by centrality score and print comparison
    for i in sorted(range(n), key=lambda i: scores_centrality[i], reverse=True):
        print(f'{i}: {scores_centrality[i] * n:.4f} | {scores_tommy[i]:.4f} | {scores_flow[i] * n:.4f} | {scores_elo[i]:.1f}')
    
    print(f'Iterations - Centrality: {total_iters_centrality}, Tommy: {total_iters_tommy}, Flow: {total_iters_flow}')
    print(f'Kendall Tau vs true ranking:')
    print(f'  Centrality: tau={tau_centrality:.4f} (p-value: {p_centrality:.4f})')
    print(f'  Tommy: tau={tau_tommy:.4f} (p-value: {p_tommy:.4f})')
    print(f'  Flow: tau={tau_flow:.4f} (p-value: {p_flow:.4f})')
    print(f'  ELO: tau={tau_elo:.4f} (p-value: {p_elo:.4f})')

def test_equal_preferences():
    """Test case: A=B (2 votes), B=C (1 vote)"""
    print("\nTesting specific case: A=B (2 votes), B=C (1 vote)")
    print("This demonstrates importance of normalization")

    custom_matrix = np.zeros((3, 3))
    # A vs B (50:50) with weight of 2
    custom_matrix[0, 1] = 100  # A->B
    custom_matrix[1, 0] = 100  # B->A
    # B vs C (50:50) with weight of 1
    custom_matrix[1, 2] = 50   # B->C
    custom_matrix[2, 1] = 50   # C->B

    print_comparison_results(custom_matrix)

def test_70_30_votes():
    """Test case: A beats B (70:30), B beats C (70:30)"""
    print("\nTesting specific case: 3 items with 70:30 votes")
    print("A beats B (70:30), B beats C (70:30)")
    
    custom_matrix = np.zeros((3, 3))
    custom_matrix[0, 1] = 70
    custom_matrix[1, 0] = 30
    custom_matrix[1, 2] = 7000
    custom_matrix[2, 1] = 3000
    
    print_comparison_results(custom_matrix)

def test_high_weight_normalization():
    """Test case: A=B (10000:10000), C>B (2:1)"""
    print("\nTesting specific case: A=B (10000:10000), C>B (2:1)")
    print("This demonstrates another normalization case")
    
    custom_matrix = np.zeros((3, 3))
    custom_matrix[0, 1] = 10000  # A->B
    custom_matrix[1, 0] = 10000  # B->A
    custom_matrix[2, 1] = 2      # C->B
    custom_matrix[1, 2] = 1      # B->C
    
    print_comparison_results(custom_matrix)

def test_raw_counts():
    """Test case with raw weights that don't sum to 1 for pairs"""
    print("\nTest with raw counts (not probabilities):")
    print("A vs B: 100:20")
    print("B vs C: 50:10")
    print("C vs A: 30:15")
    
    custom_matrix = np.zeros((3, 3))
    custom_matrix[0, 1] = 100  # A->B
    custom_matrix[1, 0] = 20   # B->A
    custom_matrix[1, 2] = 50   # B->C
    custom_matrix[2, 1] = 10   # C->B
    custom_matrix[2, 0] = 30   # C->A
    custom_matrix[0, 2] = 15   # A->C
    
    print_comparison_results(custom_matrix)
    print_implied_probabilities(custom_matrix)

def print_implied_probabilities(custom_matrix):
    """Helper function to print implied probabilities used by rank_centrality"""
    print("\nImplied probabilities used by rank_centrality:")
    items = ['A', 'B', 'C']
    for i, item1 in enumerate(items):
        for j, item2 in enumerate(items):
            if i < j:
                prob = custom_matrix[i,j] / (custom_matrix[i,j] + custom_matrix[j,i])
                print(f"{item1} vs {item2}: {prob:.2f}:{1-prob:.2f}")

def test_extreme_cycle():
    """
    Test case with a cycle where each win is progressively more dominant:
    A beats B with 100:1    (very strong)
    B beats C with 1000:1   (stronger)
    C beats A with 10000:1  (strongest)
    
    This creates an interesting tension - each next item in the cycle
    beats its predecessor more convincingly than the last.
    """
    custom_matrix = np.zeros((3, 3))
    
    # A vs B (100:1)
    custom_matrix[0, 1] = 100  # A->B
    custom_matrix[1, 0] = 1    # B->A
    
    # B vs C (1000:1)
    custom_matrix[1, 2] = 1000  # B->C
    custom_matrix[2, 1] = 1     # C->B
    
    # C vs A (10000:1)
    custom_matrix[2, 0] = 10000  # C->A
    custom_matrix[0, 2] = 1      # A->C
    
    # Get rankings from all methods
    scores_centrality = rank_centrality(custom_matrix)
    scores_tommy = rank_tommy(custom_matrix)
    scores_flow = rank_flow(custom_matrix)
    scores_elo = rank_elo(custom_matrix)
    
    print("\nTest with extreme cycle:")
    print("A beats B: 100:1   (99% preference)")
    print("B beats C: 1000:1  (99.9% preference)")
    print("C beats A: 10000:1 (99.99% preference)")
    print("\nResults:")
    print("Item: Centrality Score | Tommy Score | Flow Score | ELO Score")
    print("-" * 80)
    items = ['A', 'B', 'C']
    for i in range(3):
        print(f'{items[i]}: {scores_centrality[i]*3:.4f} | {scores_tommy[i]:.4f} | {scores_flow[i] * 3:.4f} | {scores_elo[i]:.1f}')

    # Print the implied probabilities that rank_centrality uses
    print("\nImplied probabilities used by rank_centrality:")
    for i, item1 in enumerate(items):
        for j, item2 in enumerate(items):
            if i < j:
                prob = custom_matrix[i,j] / (custom_matrix[i,j] + custom_matrix[j,i])
                print(f"{item1} vs {item2}: {prob:.4f}:{1-prob:.4f}")

    # Calculate total outgoing weight for each node
    print("\nTotal outgoing weights (used by rank_tommy):")
    for i, item in enumerate(items):
        weight = sum(custom_matrix[i,:])
        print(f"{item}: {weight:.0f}")

def compare_convergence(n, max_comparisons=100000000):
    """
    Compares how many comparisons ELO and rank_flow need to achieve correct ranking.
    
    Args:
        n: number of items to rank
        max_comparisons: maximum number of extra comparisons to try
    
    Returns:
        (elo_comparisons, flow_comparisons): tuple of comparisons needed for each method
    """
    # True ranking should be reverse order (n-1 is highest ranked)
    true_ranking = np.arange(n)[::-1]
    
    # Try increasing numbers of comparisons until both methods converge
    elo_found = False
    flow_found = False
    elo_comparisons = max_comparisons
    flow_comparisons = max_comparisons
    
    for extra in range(0, max_comparisons, max(1, n//10)):
        comparison_matrix = make_comparison_matrix(n, extra)
        
        # Check ELO ranking
        if not elo_found:
            scores_elo = rank_elo(comparison_matrix)
            # Debug print for ELO scores
            print(f"\nELO scores at {extra} extra comparisons:")
            for i in range(n):
                print(f"Item {i}: {scores_elo[i]:.1f}")
            
            # Check if higher-valued items have higher scores
            incorrect_pairs = [(i, scores_elo[i], scores_elo[i+1]) 
                             for i in range(n-1) 
                             if scores_elo[i] <= scores_elo[i+1]]
            if not incorrect_pairs:
                elo_found = True
                elo_comparisons = extra + n - 1
            else:
                print(f"ELO incorrect pairs: {incorrect_pairs}")
        
        # Check rank_flow ranking
        if not flow_found:
            scores_flow = rank_flow(comparison_matrix)
            # Debug print for flow scores
            print(f"\nFlow scores at {extra} extra comparisons:")
            for i in range(n):
                print(f"Item {i}: {scores_flow[i]:.4f}")
            
            # Check if higher-valued items have LOWER scores (reversed from ELO)
            incorrect_pairs = [(i, scores_flow[i], scores_flow[i+1]) 
                             for i in range(n-1) 
                             if scores_flow[i] >= scores_flow[i+1]]
            if not incorrect_pairs:
                flow_found = True
                flow_comparisons = extra + n - 1
            else:
                print(f"Flow incorrect pairs: {incorrect_pairs}")
        
        if elo_found and flow_found:
            break
            
        if extra % 1000 == 0:
            print(f"\nTried {extra} extra comparisons...")
            print(f"Comparison matrix sum: {np.sum(comparison_matrix)}")
    
    print(f"\nConvergence comparison for {n} items:")
    print(f"ELO needed {elo_comparisons} comparisons")
    print(f"rank_flow needed {flow_comparisons} comparisons")
    
    return elo_comparisons, flow_comparisons

if __name__ == '__main__':
    if len(sys.argv) > 1:
        n = int(sys.argv[1])
        extra_comparisons = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        iters = int(sys.argv[3]) if len(sys.argv) > 3 else 1
        
        for _ in range(iters):
            run_test(n, extra_comparisons)
        print(f'Total iterations: {total_iters_centrality + total_iters_tommy}')
        
        # Add convergence comparison
        compare_convergence(n)
    else:
        # Run all test cases
        test_equal_preferences()
        test_70_30_votes()
        test_high_weight_normalization()
        test_raw_counts()
        test_extreme_cycle()