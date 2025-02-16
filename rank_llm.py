#!/usr/bin/env python3
import numpy as np
from rank_eric import rank_flow
import sys
import json
import time
import random
from test_prompting import get_llm_comparison

class Ranker:
    def __init__(self, criteria, items):
        self.criteria = criteria
        self.items = items
        self.n = len(items)
        self.matrix = np.zeros((self.n, self.n))
        self.scores = np.ones(self.n) / self.n
        self.history = []  # Store all comparisons and rankings
        
    def select_next_pair(self):
        """Select next pair using sorted/unsorted strategy"""
        # Split items into sorted (have votes) and unsorted (no votes)
        n = len(self.items)
        voted_items = set()
        for i in range(n):
            for j in range(n):
                if self.matrix[i,j] > 0 or self.matrix[j,i] > 0:
                    voted_items.add(i)
                    voted_items.add(j)
        
        sorted_indices = list(voted_items)
        unsorted_indices = list(set(range(n)) - voted_items)
        
        # If we have unsorted items, pair one with a sorted item
        if len(unsorted_indices) > 0:
            if len(sorted_indices) > 0:
                # Pair random sorted with random unsorted
                i = random.choice(sorted_indices)
                j = random.choice(unsorted_indices)
            else:
                # Pair two random unsorted
                i, j = random.sample(unsorted_indices, 2)
        else:
            # Find adjacent pairs in ranking that haven't been compared
            sorted_by_score = sorted(enumerate(self.scores), key=lambda x: x[1], reverse=True)
            sorted_indices = [i for i, _ in sorted_by_score]
            
            # Look for adjacent pairs that haven't been compared
            for idx in range(len(sorted_indices)-1):
                i, j = sorted_indices[idx], sorted_indices[idx+1]
                if self.matrix[i,j] == 0 and self.matrix[j,i] == 0:
                    return i, j
            
            # If we get here, all adjacent pairs have been compared
            print("\nDONE! All adjacent pairs have been compared!")
            return None  # This won't be reached due to exit()
        
        return i, j

    def run(self):
        """Run the full ranking process"""
        while True:
            # Get unsorted indices
            unsorted_indices = set()
            for idx in range(self.n):
                if not any(self.matrix[idx,j] > 0 or self.matrix[j,idx] > 0 
                          for j in range(self.n)):
                    unsorted_indices.add(idx)

            pair = self.select_next_pair()
            if pair is None:
                print("Done! All adjacent pairs compared.")
                break

            left_idx, right_idx = pair
            try:
                # Get LLM comparison in both orders
                print("\nComparing forward:", self.items[left_idx], "vs", self.items[right_idx])
                score1, explanation1 = get_llm_comparison(
                    self.items[left_idx],
                    self.items[right_idx],
                    self.criteria
                )
                print(f"Forward explanation: {explanation1}, score: {score1}")
                
                print("\nComparing reverse:", self.items[right_idx], "vs", self.items[left_idx])
                score2, explanation2 = get_llm_comparison(
                    self.items[right_idx],
                    self.items[left_idx],
                    self.criteria
                )
                print(f"Reverse explanation: {explanation2}, score: {score2}")
                
                # Average the scores (inverting the second score)
                final_score = (score1 - score2) / 2
                
                # Update comparison matrix
                weight_i, weight_j = self.convert_score_to_weights(final_score)
                self.matrix[left_idx, right_idx] += weight_i
                self.matrix[right_idx, left_idx] += weight_j
                
                # Calculate new rankings
                self.scores = rank_flow(self.matrix)
                
                # Store this step in history
                self.history.append({
                    "timestamp": time.time(),
                    "comparison": {
                        "left": self.items[left_idx],
                        "right": self.items[right_idx],
                        "score": final_score,
                        "explanation": f"Forward: {explanation1}\nReverse: {explanation2}"
                    },
                    "current_rankings": [
                        {"item": item, "score": float(score)}
                        for item, score in zip(self.items, self.scores)
                        if item not in [self.items[i] for i in unsorted_indices]
                    ],
                    "unsorted_items": [self.items[i] for i in unsorted_indices]
                })
                
                # Save results after each comparison
                self.save_results('ranking_results.json')
                
                # Print progress
                print(f"Compared: {self.items[left_idx]} vs {self.items[right_idx]}")
                print(f"  Forward score: {score1:+d}")
                print(f"  Reverse score: {-score2:+d}")
                print(f"  Final score: {final_score:+.1f}")
                
            except Exception as e:
                print(f"Error: {str(e)}")
                break

    def save_results(self, output_file):
        """Save the ranking history to JSON"""
        results = {
            "criteria": self.criteria,
            "items": self.items,
            "history": self.history,
            "final_matrix": self.matrix.tolist()
        }
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)

    def convert_score_to_weights(self, score):
        """Convert -50 to 50 score into weights for comparison matrix"""
        normalized = (score + 50) / 100
        weight_a = normalized * 100
        weight_b = (1 - normalized) * 100
        return weight_a, weight_b

def main():
    if len(sys.argv) != 2:
        print("Usage: python rank_llm.py input.txt")
        sys.exit(1)
    
    # Read input
    with open(sys.argv[1]) as f:
        lines = f.readlines()
        criteria = lines[0].strip()
        items = [line.strip() for line in lines[1:] if line.strip()]
    
    # Run ranking
    ranker = Ranker(criteria, items)
    ranker.run()
    
    # Save results
    output_file = 'ranking_results.json'
    ranker.save_results(output_file)
    print(f"\nResults saved to {output_file}")

if __name__ == "__main__":
    main()
