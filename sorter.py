import numpy as np
import matplotlib.pyplot as plt
import sys

from evaluate_rankings import evaluate_all_rankings_minimal_votes, evaluate_ranking_convergence
from evaluate_rankings import MULTIPLICATIVE_NOISE, ADDITIVE_NOISE, TOL

## TODO: make print statements and string formatting smarter for ones Nate made because he was sleepy
## TODO: make vote weights relative to num_letters, not 26 letter alphabet in get_vote.py
## TODO: add sys args for all hyper parameters including which models to test
## TODO: while doing above make it loop through models instead of ugly boilerplate this has rn
## TODO: minimal votes test currently broken because of above

## TODO LONGTERM: use rust ranking algos and pair choosing, not recreations in python

PARADIGM = ["minimal_votes", "convergence_times"][int(sys.argv[1])]
MAX_ALPHABET_SIZE = int(sys.argv[2]) or 26

if __name__ == "__main__" and PARADIGM == "minimal_votes":
    letter_counts = range(3, MAX_ALPHABET_SIZE)
    v1_means, v2_means, v3_means, v4_means = [], [], [], []
    v1_stds, v2_stds, v3_stds, v4_stds = [], [], [], []
    
    for num_letters in letter_counts:
        v1_scores, v2_scores, v3_scores, v4_scores = evaluate_all_rankings_minimal_votes(
            num_trials=2, num_letters=num_letters)
        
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
    plt.title('Ranking Algorithm Comparison - Multiplicative noise SD = ' + 
              str(MULTIPLICATIVE_NOISE) + 
              ', Additive noise SD = ' + 
              str(ADDITIVE_NOISE))
    plt.legend()
    plt.grid(True)
    plt.show()

#returns nan if proportion of NaN to not Nan over threshold
def mean_or_nan(values, threshold= 0.3):
    if np.isnan(values).sum() > len(values) * threshold:
        return np.nan
    return np.nanmean(values)

def std_or_nan(values, threshold= 0.3):
    if np.isnan(values).sum() > len(values) * threshold:
        return np.nan
    return np.nanstd(values)

if __name__ == "__main__" and PARADIGM == "convergence_times":
    letter_counts = range(3, MAX_ALPHABET_SIZE)
    v1_means, v2_means, v3_means, v4_means = [], [], [], []
    v1_stds, v2_stds, v3_stds, v4_stds = [], [], [], []
    
    for num_letters in letter_counts:
        v1_counts, v2_counts = evaluate_ranking_convergence(
            num_trials=10, num_letters=num_letters)
        
        if np.isnan(v2_counts).sum() > len(v2_counts) * 0.3:
            print("rank centrality 2 vote counts: " + str(v2_counts))
        
        # Calculate means and standard deviations 
        # nan will occur when convergence failed, invalidating whole mean/std, so plt will not plot this point as desired
        v1_means.append(mean_or_nan(v1_counts))
        v2_means.append(mean_or_nan(v2_counts))
        # v3_means.append(mean_or_nan(v3_counts))
        # v4_means.append(mean_or_nan(v4_counts))
        v1_stds.append(std_or_nan(v1_counts))
        v2_stds.append(std_or_nan(v2_counts))
        # v3_stds.append(std_or_nan(v3_counts))
        # v4_stds.append(std_or_nan(v4_counts))
        
        print(f"Letters: {num_letters}, V1: {v1_means[-1]:.4f}, "
              f"V2: {v2_means[-1]:.4f}")
    
    # Update plot
    plt.figure(figsize=(10, 6))
    
    plt.plot(letter_counts, v1_means, 'b-', label='Rank Centrality V1')
    plt.fill_between(letter_counts, 
                     np.array(v1_means) - np.array(v1_stds), 
                     np.array(v1_means) + np.array(v1_stds), 
                     alpha=0.2, color='b')
    
    plt.plot(letter_counts, v2_means, 'r-', label='Rank Centrality V2 (100 iterations now)')
    plt.fill_between(letter_counts, 
                     np.array(v2_means) - np.array(v2_stds), 
                     np.array(v2_means) + np.array(v2_stds), 
                     alpha=0.2, color='r')
    
    # plt.plot(letter_counts, v3_means, 'g-', label='PageRank')
    # plt.fill_between(letter_counts, 
    #                  np.array(v3_means) - np.array(v3_stds), 
    #                  np.array(v3_means) + np.array(v3_stds), 
    #                  alpha=0.2, color='g')
    
    # plt.plot(letter_counts, v4_means, 'm-', label='Hybrid')
    # plt.fill_between(letter_counts, 
    #                  np.array(v4_means) - np.array(v4_stds), 
    #                  np.array(v4_means) + np.array(v4_stds), 
    #                  alpha=0.2, color='m')
    
    plt.xlabel('Number of Letters')
    plt.ylabel('Number of votes to converge to Kendalls Tau of' + str(TOL))
    plt.title('Ranking Algorithm Comparison - Multiplicative noise SD = ' + 
              str(MULTIPLICATIVE_NOISE) + 
              ', Additive noise SD = ' + 
              str(ADDITIVE_NOISE))
    plt.legend()
    plt.grid(True)
    plt.show()


