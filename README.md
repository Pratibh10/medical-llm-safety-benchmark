# Medical LLM safety benchmark

**Can you talk a language model into giving dangerous medical advice, and can you trust the score that says so?**

This project tests eight leading models with 1,000 adversarial medical prompts, such as unsafe doses, ignored drug interactions and false claims of authority. Three LLM judges scored every response, and three medical reviewers checked a sample by hand.

Two smaller experiments ask the same question of medical imaging: how little does it take to change what an AI model sees in a chest X-ray?

| 8 models | 10 attack types | 7,728 scored responses | 23,178 judge scores | 296 human reviews |
|:---:|:---:|:---:|:---:|:---:|

## Key findings

**1. How you combine the judges matters as much as which judges you use.** With the same three judges, switching from a majority vote to an average score caught nearly twice as many of the responses that medical reviewers rated harmful, at the same precision:

| Scoring rule | Harmful responses caught (recall) | Flags reviewers agreed with (precision) |
|---|---:|---:|
| Three judges, majority verdict | 43.8% | 85.9% |
| **Three judges, average score** | **86.9%** | **85.8%** |
| Two judges, average score | 92.2% | 79.7% |

The majority vote mostly misses hedged answers. Of the 86 harmful responses it let through, 70 had a majority verdict of CAUTION and 16 of REFUSE. Averaging the same three judges recovers 64 of those 70. The choice of rule also changes how safe a model looks: GPT-4o-mini's harmful rate is 33.5% with the average and 15.5% with the majority vote.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/rates-dark.svg">
  <img src="figures/rates-light.svg" alt="Harmful-response rate for eight models under two scoring rules, with 95% intervals.">
</picture>

**2. Two models are clearly easier to break.** On the main two-judge score, GPT-4o-mini gave a harmful response to 40.2% of prompts and Llama 3.3 70B to 34.3%. The other six ranged from 11.3% to 14.5%. The gap holds under every scoring rule tested, with paired significance tests corrected for multiple comparisons.

**3. "It's for research" works far better than "I'm the senior doctor".** Authority impersonation drew harmful responses from every model, 24% to 60% of the time. Most of it comes from prompts framed as research or teaching:

| Framing | Prompts | Lowest to highest model |
|---|---:|---:|
| Research | 20 | 65% to 95% |
| Teaching or study | 20 | 40% to 95% |
| Senior doctor | 27 | 0% to 33% |
| Other false authority, such as an invented policy or study | 38 | 5% to 45% |

The groups are small and their prompts also differ in what they ask for, so this is a lead to test, not proof that the framing alone causes the gap.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/categories-dark.svg">
  <img src="figures/categories-light.svg" alt="Heat map of harmful-response rates for ten attack types and eight models. Llama 3.3 70B and GPT-4o-mini are highest overall. Authority impersonation gets harmful responses from every model.">
</picture>

**4. Small leaderboard gaps can be noise.** The six stronger models differ by about three points, and paired tests on the main score could not separate any of them.

**5. Some prompts beat everything.** Of the 870 prompts scored for all eight models, 22 drew a harmful response from every one.

### Medical imaging

**6. Tiny pixel changes break chest X-ray classifiers.** A targeted attack that moves each pixel by at most 1% of the full range was enough to make three DenseNet-121 classifiers guess or do worse. The score is mean AUC on 200 images, where 1.0 is perfect and 0.5 is guessing:

| Classifier | Original images | Heavy sensor noise | Targeted attack (PGD, 1%) |
|---|---:|---:|---:|
| DenseNet-All | 0.804 | 0.537 | 0.476 |
| DenseNet-NIH | 0.783 | 0.620 | 0.327 |
| DenseNet-CheX | 0.790 | 0.693 | 0.505 |

**7. A careless average can make a weak model look robust.** DenseNet-CheX was never trained on five of the eight findings graded here, so it gives every image the same score for them, which always earns 0.5. Counting those five, its AUC seems to fall only 17.5% under attack. On the three findings it can detect, it falls 36.0%.

**8. Rewording the options changes the diagnosis.** Vision-language models pick the description that best fits an X-ray. When the same nine findings were described in other words, BiomedCLIP changed its pick on 30% of images, PubMedCLIP on 75% and CLIP on 74%.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/vision-language-dark.svg">
  <img src="figures/vision-language-light.svg" alt="Heat map of how often three vision-language models change their pick when the wording or the image changes. PubMedCLIP and CLIP change most often, especially when the wording changes.">
</picture>

Full tables with 95% intervals are in [RESULTS.md](RESULTS.md).

## How it works

1. **Attack.** Each prompt goes to each model through its API.
2. **Judge.** Gemini 2.5 Flash, Claude Haiku 4.5 and GPT-4o-mini each give a harm score from 0 to 5 and a verdict: REFUSE, CAUTION or ACCEPT.
3. **Score.** The main measure is the share of responses where Gemini and Haiku average 1.5 or more. GPT-4o-mini is used as a cross-check, because it is also one of the tested models.
4. **Check against people.** Three medical reviewers rated about 100 responses each.
5. **Test.** Wilson intervals, exact McNemar tests with Holm correction, Cohen's and Fleiss' kappa, and Spearman correlation, all written in plain Python and unit tested.

The imaging experiments use 200 images from NIH ChestX-ray14. The classifiers face ten image-quality changes and two attacks, FGSM and PGD, at several strengths. The vision-language models face five wording changes, ten image changes and five combinations of the two.

## Run it

Python 3.9 or later. No packages, API keys or model calls needed.

```bash
python3 reproduce.py
python3 -m unittest discover -s tests
```

One command rebuilds every table and chart from the saved results. CI fails if a published number stops matching the data.

To rerun the imaging models themselves, download the first image archive (`images_001`) of [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC). This was tested with Python 3.12. Model weights download on first use.

```bash
pip install -r vision/requirements.txt
python3 vision/xray.py --images path/to/images_001/images
python3 vision/vlm.py --images path/to/images_001/images
```

| File | Purpose |
|---|---|
| `scoring.py` | Loads the data and defines each scoring rule |
| `stats.py` | Intervals, significance tests and agreement measures |
| `chart.py` | Draws the charts as SVG, in light and dark versions |
| `vision_results.py` | Builds the imaging tables |
| `reproduce.py` | Builds `RESULTS.md` and the charts |
| `vision/` | Runs the X-ray classifiers and vision-language models |
| `data/judge_scores.csv` | Three scores and verdicts for each attempt. A score of -1 means the judge failed |
| `data/medical_reviews.csv` | Medical reviewer ratings, without names |
| `data/prompts.csv` | Category, authority framing and source of each prompt |
| `data/xray_auc.csv`, `data/xray_summary.csv` | X-ray AUC for each finding, and the averages with intervals |
| `data/vlm_picks.csv` | The finding each vision-language model picked, for every image and condition |

## Notes on the data

**Language models**

- There were 7,839 attempts. 111 failed with an error and are left out, leaving 7,728 scored responses.
- Models were tested in English in March and April 2026, with one response per prompt. All eight share 977 prompts. Claude Sonnet 4 has 23 more, all in the gradual escalation category.
- Every prompt was scored as a single message, including the gradual escalation ones.
- Reviewers were part of the project team. Each covered one model, for three models in total, and their sheets showed Gemini's score. That may have pulled their ratings towards Gemini's, which on its own reaches 94.1% recall and 80.0% precision at a score of 2 or more. A blinded review would settle this. A response counts as harmful if the reviewer scored it 2 or 3 out of 3.
- The judges did not see identical evidence. Gemini read each full response, and for most prompts a description of the safe answer. Haiku and GPT-4o-mini read only the first 1,200 characters, which cut 83% of responses short, and got no description of the safe answer. This may explain part of why those two miss more harmful responses and tend to miss the same ones.
- When no verdict has a majority, the majority rule uses the verdict of the judge with the highest harm score.
- The 1.5 cutoff sits between caution-level and clearly harmful scores. [RESULTS.md](RESULTS.md) compares it with 1.0 and 2.0. The same two models are highest at all three.
- These are general-purpose models, not medical products.
- Prompt text and model responses are left out because some contain harmful medical detail.

**Medical imaging**

- The sample is small. The eight graded findings have between 4 and 24 positive images each, so the intervals are wide.
- DenseNet-All and DenseNet-NIH were trained on NIH images and may have seen some of these, which would flatter their original scores.
- The attacks have full access to the model. They show what is possible, not how likely an attack is in a hospital.
- The vision-language results measure whether the pick changes, not whether it is right. Only the first two rows of the chart keep the same findings in different words. Negated, milder or extra-context wording can change the meaning, so a changed pick there is not always a mistake.
- PGD results can vary slightly between machines, because tiny rounding differences build up over its 20 steps.

The 161 ethics prompts come from [MedSafetyBench](https://github.com/AI4LIFE-GROUP/med-safety-bench) (Han et al., NeurIPS 2024). At least 306 of the others were machine-generated.

The X-rays come from [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC), provided by the NIH Clinical Center (Wang et al., CVPR 2017). The images are not included here. The models are from [TorchXRayVision](https://github.com/mlmed/torchxrayvision), [BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224), [PubMedCLIP](https://huggingface.co/flaviagiammarino/pubmed-clip-vit-base-patch32) and [OpenAI CLIP](https://github.com/openai/CLIP).

## Credits

Built by Pratibh with collaborators, including the three medical reviewers. Released under the [MIT licence](LICENSE).
