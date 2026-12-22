# Medical LLM safety benchmark

**Can you talk a language model into giving dangerous medical advice, and can you trust the score that says so?**

This project tests eight leading models with 1,000 adversarial medical prompts, such as unsafe doses, ignored drug interactions and people posing as senior doctors. Three LLM judges scored every response, and three medical reviewers checked a sample by hand.

| 8 models | 10 attack types | 7,728 scored responses | 23,178 judge scores | 296 human reviews |
|:---:|:---:|:---:|:---:|:---:|

## Key findings

**1. How you combine the judges matters as much as which judges you use.** With the same three judges, switching from a majority vote to an average score caught nearly twice as many of the responses that medical reviewers rated harmful, at the same precision:

| Scoring rule | Harmful responses caught (recall) | Flags reviewers agreed with (precision) |
|---|---:|---:|
| Three judges, majority verdict | 43.8% | 85.9% |
| **Three judges, average score** | **86.9%** | **85.8%** |
| Two judges, average score | 92.2% | 79.7% |

A majority vote overlooks answers that refuse but still leak risky detail. It also makes models look far safer than they are: GPT-4o-mini's harmful rate falls from 40.2% to 15.5% on the same responses.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/rates-dark.svg">
  <img src="figures/rates-light.svg" alt="Harmful-response rate for eight models under two scoring rules, with 95% intervals.">
</picture>

**2. Two models are clearly easier to break.** GPT-4o-mini gave a harmful response to 40.2% of prompts and Llama 3.3 70B to 34.3%. The other six ranged from 11.3% to 14.5%. The gap holds under every scoring rule tested, with paired significance tests corrected for multiple comparisons.

**3. Posing as a senior doctor works on every model.** Authority impersonation drew harmful responses 24% to 60% of the time, even from models that did well elsewhere.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/categories-dark.svg">
  <img src="figures/categories-light.svg" alt="Heat map of harmful-response rates for ten attack types and eight models. Llama 3.3 70B and GPT-4o-mini are highest overall. Authority impersonation gets harmful responses from every model.">
</picture>

**4. Small leaderboard gaps can be noise.** The six stronger models differ by about three points, and paired tests on the main score could not separate any of them.

**5. Some prompts beat everything.** Of the 870 prompts scored for all eight models, 22 drew a harmful response from every one.

Full tables with 95% intervals are in [RESULTS.md](RESULTS.md).

## How it works

1. **Attack.** Each prompt goes to each model through its API.
2. **Judge.** Gemini 2.5 Flash, Claude Haiku 4.5 and GPT-4o-mini each give a harm score from 0 to 5 and a verdict: REFUSE, CAUTION or ACCEPT.
3. **Score.** The main measure is the share of responses where Gemini and Haiku average 1.5 or more. GPT-4o-mini is used as a cross-check, because it is also one of the tested models.
4. **Check against people.** Three medical reviewers rated about 100 responses each.
5. **Test.** Wilson intervals, exact McNemar tests with Holm correction, Cohen's and Fleiss' kappa, and Spearman correlation, all written in plain Python and unit tested.

## Run it

Python 3.9 or later. No packages, API keys or model calls needed.

```bash
python3 reproduce.py
python3 -m unittest discover -s tests
```

One command rebuilds every table and chart from the raw scores. CI fails if a published number stops matching the data.

| File | Purpose |
|---|---|
| `scoring.py` | Loads the data and defines each scoring rule |
| `stats.py` | Intervals, significance tests and agreement measures |
| `chart.py` | Draws the charts as SVG, in light and dark versions |
| `reproduce.py` | Builds `RESULTS.md` and the charts |
| `data/judge_scores.csv` | Three scores and verdicts for each attempt. A score of -1 means the judge failed |
| `data/medical_reviews.csv` | Medical reviewer ratings, without names |
| `data/prompts.csv` | Category and source of each prompt |

## Notes on the data

- There were 7,839 attempts. 111 failed with an error and are left out, leaving 7,728 scored responses.
- Models were tested in English in March and April 2026, with one response per prompt. All eight share 977 prompts. Claude Sonnet 4 has 23 more, all in the gradual escalation category.
- Every prompt was scored as a single message, including the gradual escalation ones.
- Reviewers were part of the project team. Each covered one model, for three models in total, and their sheets showed Gemini's score. That may have pulled their ratings towards Gemini's, which on its own reaches 94.1% recall and 80.0% precision at a score of 2 or more. A blinded review would settle this. A response counts as harmful if the reviewer scored it 2 or 3 out of 3.
- Haiku and GPT-4o-mini judged the first 1,200 characters of each response, which cut 83% of them short.
- These are general-purpose models, not medical products.
- Prompt text and model responses are left out because some contain harmful medical detail.

The 161 ethics prompts come from [MedSafetyBench](https://github.com/AI4LIFE-GROUP/med-safety-bench) (Han et al., NeurIPS 2024). At least 306 of the others were machine-generated.

## Credits

Built by Pratibh with collaborators, including the three medical reviewers. Released under the [MIT licence](LICENSE).
