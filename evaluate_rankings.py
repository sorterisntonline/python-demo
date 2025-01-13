import sys

import random
import string
import numpy as np
from scipy.stats import kendalltau

from get_vote import get_vote_weight
from ranking_algos import rank_centrality, rank_centrality_v2, rank_pagerank, rank_hybrid

MULTIPLICATIVE_NOISE = 0.15
ADDITIVE_NOISE = 0.03

#acceptable Kendalls Tau score for convergence tests
TOL = 0.96


def generate_initial_comparisons(letters):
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
        weight = get_vote_weight(existing_letter, new_letter, multiplicative_noise_sd=MULTIPLICATIVE_NOISE, additive_noise_sd=ADDITIVE_NOISE)
        
        # Add the weight directly to the appropriate position
        comparison_matrix[idx1][idx2] += 100 - weight  # left wins
        comparison_matrix[idx2][idx1] += weight        # right wins
        
        # Add new letter to graph
        letters_in_graph.append(new_letter)
    
    return comparison_matrix

def add_pair(letters, ranking, comparison_matrix, method="default"):
    letter_to_index = {letter: idx for idx, letter in enumerate(letters)}
    i,j = 0, 1
    loopback_count = 1
    idx1, idx2 = letter_to_index[ranking[i]], letter_to_index[ranking[j]]
    while comparison_matrix[idx1][idx2] != 0:
        i += 1
        j += 1
        if j == len(ranking):
            loopback_count += 1
            if loopback_count == len(ranking):
                raise Exception("every possible vote already cast, test suite should not try to generate pair")
            i = 0
            j = loopback_count
        idx1, idx2 = letter_to_index[ranking[i]], letter_to_index[ranking[j]]

    weight = get_vote_weight(ranking[i], ranking[j], multiplicative_noise_sd=MULTIPLICATIVE_NOISE, additive_noise_sd=ADDITIVE_NOISE)
    
    # Add the weight directly to the appropriate position
    comparison_matrix[idx1][idx2] += 100 - weight  # left wins
    comparison_matrix[idx2][idx1] += weight        # right wins
    
    return comparison_matrix
    

def get_true_ranking(letters):
    """
    Returns the true ranking (alphabetical order) of letters
    """
    return sorted(letters)

def evaluate_all_rankings_minimal_votes(num_trials, num_letters):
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
        comparison_matrix = generate_initial_comparisons(test_letters)
        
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

def evaluate_ranking_convergence(num_trials, num_letters):
    """
    Evaluate number of votes to converge to Kendall tau of TOL on set of n letters

    Args:
        num_trials: how mant times each alg is run
    Returns:
        list of convergence times (number of votes needed to converge to Kendall Tau of TOL) or NaN if convergence failed
        after every possible vote
    """
    test_letters = list(string.ascii_uppercase[:num_letters])
    true_ranking = get_true_ranking(test_letters)
    
    v1_convergence_times = []
    v2_convergence_times = []
    # v3_convergence_times = []
    # v4_convergence_times = []  
    
    for _ in range(num_trials):
        comparison_matrix = generate_initial_comparisons(test_letters)
        
        # Original methods...

        tau_v1 = 0
        votes_v1 = num_letters - 1
        v1_matrix = comparison_matrix.copy()
        scores_v1 = rank_centrality(v1_matrix)
        # don't keep voting if every possible vote made, else vote until ranking converges
        while tau_v1 < TOL and v1_matrix.size - np.count_nonzero(v1_matrix) > num_letters:
            pred_ranking_v1 = [letter for letter, _ in 
                            sorted(zip(test_letters, scores_v1), key=lambda x: x[1], reverse=True)]
            tau_v1, _ = kendalltau(true_ranking, pred_ranking_v1)
            v1_matrix = add_pair(test_letters, pred_ranking_v1, v1_matrix)
            scores_v1 = rank_centrality(v1_matrix)
            votes_v1 += 1
        if tau_v1 < TOL:
            votes_v1 = float('nan')
        v1_convergence_times.append(votes_v1)
        
        tau_v2 = 0
        votes_v2 = num_letters - 1
        v2_matrix = comparison_matrix.copy()
        scores_v2 = rank_centrality(v2_matrix)
        # don't keep voting if every possible vote made, else vote until ranking converges
        while tau_v2 < TOL and v2_matrix.size - np.count_nonzero(v2_matrix) > num_letters:
            pred_ranking_v2 = [letter for letter, _ in 
                            reversed(sorted(zip(test_letters, scores_v2), key=lambda x: x[1], reverse=True))]
            tau_v2, _ = kendalltau(true_ranking, pred_ranking_v2)
            v2_matrix = add_pair(test_letters, pred_ranking_v2, v2_matrix)
            scores_v2 = rank_centrality_v2(v2_matrix)
            votes_v2 += 1
        if tau_v2 < TOL:
            votes_v2 = float('nan')
        # print('v2 vote matrix: ', v2_matrix, ' tau value: ', tau_v2,'\n\n\n')
        v2_convergence_times.append(votes_v2)
        
        # tau_v3 = 0
        # votes_v3 = num_letters - 1
        # v3_matrix = comparison_matrix.copy()
        # scores_v3 = rank_pagerank(v3_matrix)
        # # don't keep voting if every possible vote made, else vote until ranking converges
        # while tau_v3 < TOL and v3_matrix.size - np.count_nonzero(v3_matrix) > num_letters:
        #     pred_ranking_v3 = [letter for letter, _ in 
        #                     sorted(zip(test_letters, scores_v3), key=lambda x: x[1], reverse=True)]
        #     tau_v3, _ = kendalltau(true_ranking, pred_ranking_v3)
        #     v3_matrix = add_pair(test_letters, pred_ranking_v3, v3_matrix)
        #     scores_v3 = rank_pagerank(v3_matrix)
        #     votes_v3 += 1
        # if tau_v3 < TOL:
        #     votes_v3 = float('nan')
        # v3_convergence_times.append(votes_v3)
        
        # # New hybrid method
        # tau_v4 = 0
        # votes_v4 = num_letters - 1
        # v4_matrix = comparison_matrix.copy()
        # scores_v4 = rank_hybrid(v4_matrix)
        # # don't keep voting if every possible vote made, else vote until ranking converges
        # while tau_v4 < TOL and v4_matrix.size - np.count_nonzero(v4_matrix) > num_letters:
        #     pred_ranking_v4 = [letter for letter, _ in 
        #                     sorted(zip(test_letters, scores_v4), key=lambda x: x[1], reverse=True)]
        #     tau_v4, _ = kendalltau(true_ranking, pred_ranking_v4)
        #     v4_matrix = add_pair(test_letters, pred_ranking_v4, v4_matrix)
        #     scores_v4 = rank_hybrid(v4_matrix)
        #     votes_v4 += 1
        # if tau_v4 < TOL:
        #     votes_v4 = float('nan')
        # v4_convergence_times.append(votes_v4)
    
    return v1_convergence_times, v2_convergence_times#, v3_convergence_times, v4_convergence_times

