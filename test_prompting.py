import os
import re
import requests
import json
from typing import Tuple
from dotenv import load_dotenv

load_dotenv()

def get_llm_comparison(item_a: str, item_b: str, criteria: str, model: str = "anthropic/claude-3.5-sonnet") -> Tuple[int, str]:
    """
    Get LLM comparison between two items
    Returns (score, explanation) where score is between -50 and +50
    
    Args:
        item_a: First item to compare
        item_b: Second item to compare
        criteria: Criteria for comparison
        model: LLM model to use (default: "gpt-4")
    """
    prompt = f"""You are comparing two items based on a specific criteria.

Question: {criteria}

Items to compare:
{item_a}
---------
{item_b}

Please compare these items by:
1. Explain your reasoning in three sentences
2. Finally, provide a SCORE: from -50 (strongly favor A) to +50 (strongly favor B)

Your response should be structured like this example:
Football
---------
Soccer

REASONING:
I'd have to go with soccer, as I'm captivated by the continuous flow of play and the way it demands such precise footwork and spatial awareness. There's something mesmerizing about watching skilled players weave through defenses and execute perfectly timed passes without using their hands. While I respect the strategic complexity of American football, the global nature of soccer and its accessibility to players of all backgrounds really resonates with me.
SCORE: +30

Your response:"""

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("Please set OPENROUTER_API_KEY environment variable")

    response = requests.post(
        url="https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "X-Title": "Contribution Ranker",
        },
        data=json.dumps({
            "model": model,
            "messages": [{
                "role": "user",
                "content": prompt
            }]
        })
    )
    
    if response.status_code != 200:
        raise Exception(f"API call failed: {response.text}")
        
    response_data = response.json()
    if 'error' in response_data:
        raise Exception(f"API error: {response_data['error']}")
    
    if 'choices' not in response_data:
        raise Exception(f"Unexpected API response format: {response_data}")
        
    # Extract response text
    text = response_data['choices'][0]['message']['content']
    
    # Find last number with SCORE: prefix
    score_match = re.search(r'SCORE:\s*([+-]?\d+)(?:\s|$)', text)
    if not score_match:
        raise ValueError(f"Could not find score in response: {text}")
    
    score = int(score_match.group(1))
    if not (-50 <= score <= 50):
        raise ValueError(f"Score {score} outside valid range -50 to +50")
    
    # Everything before the score is the explanation
    explanation = text[:score_match.start()].strip()
    
    return score, explanation

def test_prompting():
    """Test the LLM prompting and response parsing"""
    test_cases = [
        {
            "item_a": "Albert Einstein",
            "item_b": "Isaac Newton",
            "criteria": "who has made the greater contribution to science?",
            "model": "claude-3-sonnet"
        },
        {
            "item_a": "Python",
            "item_b": "JavaScript",
            "criteria": "which is better for web development?",
            "model": "gpt-4"
        }
    ]
    
    for case in test_cases:
        print(f"\nTesting comparison: {case['item_a']} vs {case['item_b']}")
        print(f"Criteria: {case['criteria']}")
        try:
            score, explanation = get_llm_comparison(**case)
            print(f"Score: {score:+d}")
            print(f"Explanation: {explanation}")
        except Exception as e:
            print(f"Error: {str(e)}")

if __name__ == "__main__":
    test_prompting() 