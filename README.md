# Predicting COVID-19 Hospitalization with LLM Prompting

This was the LLM assignment for AI 380H - Fall 2026. We had to use an LLM to predict a healthcare outcome and compare prompting methods against classic ML.

I decided to go with COVID-19 hospitalization: if we're able to have information on the day someone's diagnosed, can an LLM guess whether they'll end up in the hospital?

I went with COVID-19 hospitalization: given what's known on the day someone is diagnosed, can an LLM guess whether they'll end up in the hospital?

## Data

I used MITRE's [Synthea COVID-19 dataset](https://synthea.mitre.org/downloads) (10k synthetic patients). 8,820 had COVID-19, and 21.2% of them were hospitalized. I defined hospitalization the same way MITRE did: an inpatient admission with COVID-19 as the reason.

Again, the data that I ended up using for this project was synthetic.
The data isn't in the repo but can be found at the link above. To run it, download the 10k COVID-19 CSVs and put `patients.csv`, `conditions.csv`, and `encounters.csv` in a `data/` folder.

## Setup
Because of the nature of the project, every patient becomes a short text summary comprised of age and sex, chronic conditions, and first visit symptoms.

I had to watch for data leakage. Pneumonia, hypoxemia, and respiratory distress showed up in 100% of hospitalized patients and 0% of everyone else, because they get recorded at admission. So I took those out, and there's an `assert` to make sure they stay out.

I started w/ the Gemini API but decided to swap to Qwen3 8B locally bc. of rate limits. To save my own sanity and time, I cached answers.

Every prompt asks for a risk score (0 to 100) and a YES/NO answer. The test set is 50 patients (25 hospitalized, 25 not).

## What'd I do?

Within my notebook, I compared these methods on the same test set:

* Zero shot, zero shot with a role, one shot
* Few shot with random examples, and few shot with the most similar examples (KATE)
* Zero shot and few shot chain of thought
* Tree of thoughts: three "experts" (age/sex, conditions, symptoms) reason separately, then a judge decides
* Logistic regression on structured data (about 8,700 patients), and on word counts
* Bonus: Qwen3 embeddings fed into logistic regression

## What'd I find?

| Method | F1 | AUC |
|---|---|---|
| Tree of thoughts | 0.712 | 0.740 |
| Zero shot + role | | 0.730 |
| Logistic regression | 0.64 | 0.725 |
| Word counts + logistic regression | 0.54 | 0.64 |
| Embeddings + logistic regression | | 0.65 |

Tree of thoughts and zero shot with a role did about as well as a logistic regression trained on thousands of patients. However. with only 50 test patients, all the confidence intervals overlap, so I can't say any one method actually won.

## How to run?

```bash
ollama pull qwen3:8b
ollama pull qwen3-embedding:0.6b
pip install pandas numpy scikit-learn matplotlib requests
```

Add the data, then run the notebook top to bottom. A full run took me about 15 to 20 minutes.

## Files

* `covid_llm_tutorial_apsc.ipynb`: the full pipeline
* `slides`: the presentation

## Notes

* Synthetic patients follow simulated rules, so this might not hold up on real data
* Small test set
* Only one LLM
