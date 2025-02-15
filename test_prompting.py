import os
import re
import requests
import json
from typing import Tuple

def get_llm_comparison(item_a: str, item_b: str, criteria: str) -> Tuple[int, str]:
    """
    Get LLM comparison between two items
    Returns (score, explanation) where score is between -50 and +50
    """
    prompt = f"""You are comparing two items based on a specific criteria.

Question: {criteria}

Items to compare:
A: {item_a}
B: {item_b}

Please compare these items by:
1. First, carefully analyze both items' merits related to the criteria
2. Explain your reasoning in one sentence
3. Finally, provide a score from -50 (strongly favor B) to +50 (strongly favor A)

Your response should be structured like this example:
ANALYSIS:
Einstein's theory of relativity fundamentally changed our understanding of space and time, introducing concepts that revolutionized physics. His work led to numerous practical applications including GPS and nuclear power.

Newton's laws of motion and gravity provided the foundation for classical mechanics and influenced centuries of scientific thought. His mathematical frameworks are still used extensively today.

SCORE: +30

Your response:"""

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("Please set OPENROUTER_API_KEY environment variable")

    response = requests.post(
        url="https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "HTTP-Referer": "https://github.com/ericthelemur/rank",
            "X-Title": "Contribution Ranker",
        },
        data=json.dumps({
            "model": "openai/gpt-4o-mini",
            "messages": [{
                "role": "user",
                "content": prompt
            }]
        })
    )
    
    if response.status_code != 200:
        raise Exception(f"API call failed: {response.text}")
        
    # Extract response text
    text = response.json()['choices'][0]['message']['content']
    
    # Find last number with SCORE: prefix
    score_match = re.search(r'SCORE:\s*([+-]?\d+)\s*$', text)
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
            "criteria": "who has made the greater contribution to science?"
        },
        {
            "item_a": "Python",
            "item_b": "JavaScript",
            "criteria": "which is better for web development?"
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