# Health recipe: can a model on Looper grade it? Forecast, written before the run

`goaly/healthbench` trains and scores with graders from outside Goaly: `openai/gpt-oss-120b` for training and an OpenAI model for HealthBench. Looper serves
neither ([its models](https://looper.goaly.ai/wiki/models.html)), so the recipe can't run on Looper credits alone.

HealthBench publishes physicians' verdicts on whether answers meet 34 rubric criteria, and a way to score a grader against them
([Arora et al., 2025](https://arxiv.org/abs/2505.08775); `healthbench_meta_eval.py` in simple-evals). I ask two models on Looper the recipe's own grading
question about 1,000 of those rows, and score them the same way.

For scale, the paper reports GPT-4.1's macro F1 between 0.57 and 0.71 by theme, and the typical physician's, against other physicians, between 0.57 and 0.73.

**Forecast:**

1. **Qwen3.6-35B-A3B:** macro F1 by theme between 0.60 and 0.70, inside the physicians' range.
2. **Qwen3.5-9B:** at least 0.02 below the 35B.
3. **Both** beat a grader that always says "met" by at least 0.15.
4. **Both** say "met" more often than physicians do.

**Cost:** under $2. The run stops at 3 million tokens a model.

**What this can't show:** whether training against such a grader would work as well. It checks verdicts on a fixed set of answers, on an English test set,
on 34 criteria that many conversations share. A trained model would learn to please its grader, which agreement on fixed answers doesn't measure.
