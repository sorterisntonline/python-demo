import matplotlib.pyplot as plt
import re

# Input data as a string
data = """1. rust (0.3221)
2. typescript (0.1387)
3. golang (0.1094)
4. python (0.0958)
5. elixir (0.0653)
6. kotlin (0.0519)
7. c# (0.0426)
8. scala (0.0355)
9. haskell (0.0270)
10. dart (0.0249)
11. ruby (0.0188)
12. c++ (0.0162)
13. c (0.0144)
14. clojure (0.0128)
15. javascript (0.0088)
16. java (0.0070)
17. erlang (0.0039)
18. swift (0.0031)
19. php (0.0016)"""

# Parse the data using regex
pattern = r'(\d+)\.\s+(\w+(?:\+\+|#)?)\s+\(([0-9.]+)\)'
matches = re.findall(pattern, data)

# Separate data into lists
languages = [match[1] for match in matches]
values = [float(match[2]) for match in matches]

# Create figure and axis with larger size
plt.figure(figsize=(12, 8))

# Create horizontal bar chart
bars = plt.barh(languages[::-1], values[::-1])  # Reverse lists to show highest values at top

# Customize the chart
plt.title('Programming Language Popularity', fontsize=14, pad=20)
plt.xlabel('Score', fontsize=12)

# Add value labels on the bars
for bar in bars:
    width = bar.get_width()
    plt.text(width, bar.get_y() + bar.get_height()/2, 
             f'{width:.4f}', 
             ha='left', va='center', fontsize=10)
    
# Adjust layout to prevent label cutoff
plt.tight_layout()

# Save the plot
plt.savefig('language_popularity.png', dpi=300, bbox_inches='tight')
