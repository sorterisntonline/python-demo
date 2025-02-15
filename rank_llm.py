#!/usr/bin/env python3
import numpy as np
from rank_eric import rank_flow
import sys
import random
from textual.app import App
from textual.widgets import Static
from textual.containers import Horizontal
from textual.reactive import reactive
from test_prompting import get_llm_comparison  # Add this import at the top

class VoteHistory(Static):
    """Widget to display vote history"""
    votes = reactive([])

    def add_vote(self, item_a, item_b, score, explanation):
        self.votes.append(f"{item_a} vs {item_b} → {score:+d} ({explanation})")
        self.refresh()

    def render(self):
        return "\n".join(reversed(self.votes[-20:]))  # Show last 20 votes

class Rankings(Static):
    """Widget to display current rankings and unsorted items"""
    def update_rankings(self, items, scores, unsorted_indices):
        # Get sorted items (excluding unsorted ones)
        sorted_items = [(item, score) for item, score in zip(items, scores) 
                       if items.index(item) not in unsorted_indices]
        sorted_items.sort(key=lambda x: x[1], reverse=True)
        
        # Format sorted rankings
        ranking_text = "Current Rankings:\n\n"
        for i, (item, score) in enumerate(sorted_items, 1):
            ranking_text += f"{i}. {item} ({score:.4f})\n"
        
        # Add unsorted items section
        if unsorted_indices:
            ranking_text += "\nUnsorted Items:\n"
            for idx in unsorted_indices:
                ranking_text += f"• {items[idx]}\n"
        
        self.update(ranking_text)

class RankingApp(App):
    CSS = """
    Horizontal {
        width: 100%;
        height: 100%;
    }
    
    .box {
        height: 100%;
        padding: 1 2;
        width: 50%;
        background: $surface;
        color: $text;
        overflow-y: auto;
        margin: 1;
    }

    Rankings {
        background: $surface;
        color: $text;
        min-height: 100%;
    }

    VoteHistory {
        background: $surface;
        color: $text;
        min-height: 100%;
    }
    """

    def __init__(self, criteria, items):
        super().__init__()
        self.criteria = criteria
        self.items = items
        self.n = len(items)
        self.matrix = np.zeros((self.n, self.n))
        self.scores = np.ones(self.n) / self.n

    def compose(self):
        yield Horizontal(
            Rankings(id="rankings", classes="box"),
            VoteHistory(id="votes", classes="box"),
        )

    def on_mount(self):
        self.rankings = self.query_one("#rankings")
        self.vote_history = self.query_one("#votes")
        
        # Initial rankings display
        self.rankings.update_rankings(self.items, self.scores, [])
        
        # Start comparison loop
        self.set_interval(0.001, self.do_comparison)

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

    def do_comparison(self):
        """Perform one comparison and update display"""
        pair = self.select_next_pair()
        if pair is None:  # This is a safeguard
            self.vote_history.add_vote("DONE!", "", 0, "All adjacent pairs have been compared.\nFinal rankings are now stable.")
            return
        
        left_idx, right_idx = pair
        try:
            # Use the LLM comparison function
            score, explanation = get_llm_comparison(
                self.items[left_idx],
                self.items[right_idx],
                self.criteria
            )
            
            # Update comparison matrix
            weight_i, weight_j = self.convert_score_to_weights(score)
            self.matrix[left_idx, right_idx] += weight_i
            self.matrix[right_idx, left_idx] += weight_j
            
            # Get unsorted indices
            unsorted_indices = set()
            for idx in range(self.n):
                if not any(self.matrix[idx,j] > 0 or self.matrix[j,idx] > 0 
                          for j in range(self.n)):
                    unsorted_indices.add(idx)
            
            # Calculate new rankings
            self.scores = rank_flow(self.matrix)
            
            # Update displays
            self.rankings.update_rankings(self.items, self.scores, list(unsorted_indices))
            self.vote_history.add_vote(
                self.items[left_idx],
                self.items[right_idx],
                score,
                explanation
            )
        except Exception as e:
            self.vote_history.add_vote("ERROR", "", 0, f"API call failed: {str(e)}")

    def convert_score_to_weights(self, score):
        """Convert -50 to 50 score into weights for comparison matrix"""
        normalized = (score + 50) / 100
        weight_a = normalized * 100
        weight_b = (1 - normalized) * 100
        return weight_a, weight_b

def read_input(filename):
    """Read the ranking criteria and items from input file"""
    with open(filename, 'r') as f:
        lines = f.readlines()
    criteria = lines[0].strip()
    items = [line.strip() for line in lines[1:] if line.strip()]
    return criteria, items

def main():
    if len(sys.argv) != 2:
        print("Usage: python rank_llm.py input.txt")
        sys.exit(1)
    
    criteria, items = read_input(sys.argv[1])
    app = RankingApp(criteria, items)
    app.run()

if __name__ == "__main__":
    main()
