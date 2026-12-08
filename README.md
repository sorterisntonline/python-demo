# python-demo

A small demonstration that N items can be ranked with N−1 votes, as long as
each vote is a share ("A over B, 70 to 30") and not a bare yes or no.

A full comparison of 26 items is 325 pairs. This repo ranks them exactly from 25.

## The proof: `ranking_algos.py`

The script gives item `i` a hidden true score of `i + 1`, then:

1. Builds a **random spanning tree** over the items: each item in a random
   order is compared once with a randomly chosen item that is already in
   the tree. That is N−1 comparisons, on random pairs, not a tidy chain
   of neighbours.
2. Records each comparison as the exact share the true scores imply: item
   `j` is preferred to item `i` with share `(j + 1) / (i + j + 2)`.
3. Runs [rank centrality](https://arxiv.org/abs/1209.1688) (Negahban, Oh
   and Shah, 2012) on those votes: a random walk that crosses each compared
   pair in proportion to the shares. The time the walk spends on an item is
   its score.

The recovered scores equal the hidden ones.

```
$ pip install numpy scipy
$ python ranking_algos.py 26
25: 0.0741 (25.9999)
24: 0.0712 (25.0001)
...
1: 0.0057 (2.0000)
0: 0.0028 (1.0000)
```

The number in brackets is the recovered score rescaled; it should be the
item number plus one. Usage is
`python ranking_algos.py num_items [extra_comparisons [repeats]]`.

### How far it holds

Run over fresh random trees, solving to a tight tolerance (`tol=1e-13`):

| Items | Votes | All pairs | Largest relative error in any score | Order exactly right |
|------:|------:|----------:|------------------------------------:|:-------------------:|
| 5     | 4     | 10        | 3e-12 | 20 of 20 trees |
| 26    | 25    | 325       | 2e-10 | 20 of 20 |
| 100   | 99    | 4,950     | 2e-9  | 20 of 20 |
| 300   | 299   | 44,850    | 3e-8  | 20 of 20 |
| 1,000 | 999   | 499,500   | 3e-6  | 3 of 3 |

Two limits to keep in mind:

- **The votes here are noise-free.** Each one is the exact ratio of two true
  scores. With N−1 such ratios on a connected tree, all N scores are pinned
  down, and the walk on a tree returns exactly those ratios. Real votes are
  noisy, so N−1 gives a complete ranking but a rough one, and extra votes
  sharpen it (see the next section).
- **The cost moves from votes to iterations.** A tree is the slowest graph
  for the walk to settle on. Iterations to converge grow roughly with N²:
  about 5,000 for 26 items, 50,000 for 100, 230,000 for 300 and 940,000 for
  1,000. With the script's default tolerance (`1e-8`) the walk stops early
  on large trees: at 300 items the order was exactly right in 18 of 20 trees.
  Pass a tighter `tol` for large N. A few extra random comparisons
  (`extra_comparisons`) also make it settle much faster.

## The same thing with a language model: `rank_llm.py`

`rank_llm.py` replaces the synthetic votes with a model's answers, through
OpenRouter.

- **Vote.** The model is shown two items and a question, gives three
  sentences of reasoning, then a score from −50 to +50. Each pair is asked
  in both orders and the two scores are averaged to cancel position bias.
- **Pairs.** While any item has no votes, it is compared with a random item
  that has some. That is the random spanning tree again, so after N−1 votes
  every item is ranked. After that, the script compares items that are next
  to each other in the current ranking and have not met, until every
  adjacent pair has been compared.

```
$ pip install numpy scipy requests python-dotenv
$ export OPENROUTER_API_KEY=...
$ python rank_llm.py languages.txt openai/gpt-4o
```

The input file is a question on the first line and one item per line after
it. Results are written to `static/` as JSON, one step per vote, with the
model's reasoning. `server.py` serves a replay viewer for them
(`pip install flask`, `python server.py`, port 8080); a hosted copy is at
<https://sorter-proof.fly.dev/>.

### What the saved runs show

`static/` holds 20 runs: three questions, 19 or 20 items each, several models.

**Votes needed.** Every run had a full ranking after N−1 votes and stopped
by itself after 53 to 83 votes, on average 37% of all pairs.

| Point in the run | Rank correlation with that run's final ranking (mean of 20 runs) |
|---|---:|
| First full ranking (N−1 tree votes) | 0.77 |
| After 2 × N votes | 0.93 |

So with real, noisy votes the tree alone gets most of the order and
doubling the votes gets nearly all of it. "Final" here means the ranking
when the run stopped, not a ranking from all pairs.

**What the models said.**

| Question | Runs | Top | Bottom | Agreement between runs (mean rank correlation) |
|---|---:|---|---|---:|
| "which programming language do you like more?" | 10 | Rust or Python first in 8 runs, Elixir in 2 | PHP last in 9 of 10 | 0.75 |
| "who is your preferred philosipher?" | 5 | Simone de Beauvoir or Zhuangzi first in all 5 | Marx or Hegel last in all 5 | 0.76 |
| "who is the more influential in the field of ai?" | 5 | Alan Turing first in 4, Geoffrey Hinton in 1 | Jakob Uszkoreit or Chris Olah last in 4 of 5 | 0.91 |

Three repeat runs of the same model on the languages question
(`claude-3.5-sonnet`) correlate 0.78 to 0.94 with each other, not much more
than different models agree with each other. The factual question (influence in AI)
is far more stable across models than the two questions of taste.

## Files

| File | What it is |
|---|---|
| `ranking_algos.py` | Rank centrality and the N−1 vote proof |
| `rank_llm.py` | Ranks the lines of a text file with a model |
| `test_prompting.py` | The prompt and the score parser |
| `*.txt` | Question and item lists |
| `static/*.json` | Saved runs, one step per vote |
| `static/index.html`, `server.py` | Replay viewer |

## Further reading

A larger experiment built on the same idea, with batched votes, six models
and 7,957 items per ranking:
<https://tommy.isnt.online/post/which-church-do-the-ai-models-belong-to>
