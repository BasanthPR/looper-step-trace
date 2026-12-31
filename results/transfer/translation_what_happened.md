# Translation: against its forecast (about $0.29)

[The forecast](forecast.md) was committed before the run. Goaly's `translation-sft` recipe trains Qwen3.5-9B on five English-Spanish pairs and stops there; it is a
first example of supervised training and has no evaluation. I kept its model, prompt and data source, and asked what training adds when the model can
already translate.

Each model translated the same 1,000 sentences: 500 everyday ones from Tatoeba, where the training pairs come from, and 500 from the news (NTREX-128). Scores are
out of 100. Brackets are 95% intervals of the change from the untrained model, over sentences. The two sets of 4,096 pairs share 107.

| Sentences | Trained on | chrF | Change | COMET | Change |
|---|---|---|---|---|---|
| Everyday | nothing | 75.7 | | 92.0 | |
| Everyday | five pairs, 10 steps | 71.0 | -4.7 (-6.1 to -3.3) | 90.6 | -1.5 (-2.0 to -1.0) |
| Everyday | 4,096 pairs, one pass | 78.0 | +2.3 (+1.1 to +3.5) | 92.4 | +0.3 (-0.1 to +0.8) |
| Everyday | 4,096 other pairs | 77.5 | +1.8 (+0.7 to +2.9) | 92.6 | +0.5 (+0.1 to +1.0) |
| Everyday | coding problems | 75.6 | -0.1 (-0.2 to +0.1) | 92.0 | 0.0 (-0.1 to 0.0) |
| News | nothing | 62.9 | | 86.6 | |
| News | five pairs, 10 steps | 60.3 | -2.6 (-3.3 to -2.0) | 85.4 | -1.2 (-1.5 to -0.8) |
| News | 4,096 pairs, one pass | 62.7 | -0.3 (-1.0 to +0.5) | 85.0 | -1.5 (-2.0 to -1.1) |
| News | 4,096 other pairs | 62.5 | -0.4 (-1.1 to +0.3) | 85.1 | -1.5 (-1.9 to -1.1) |
| News | coding problems | 62.8 | -0.1 (-0.3 to +0.1) | 86.6 | 0.0 (-0.1 to +0.1) |

| Forecast | What happened | Verdict |
|---|---|---|
| 6. Five pairs: loss under 0.2, no gain on either set | Loss 0.0007. Worse on both sets by both measures | Right, but I expected no gain and got a loss |
| 7. 4,096 pairs: everyday chrF up 2 to 5 | +2.3 and +1.8 | Right in direction, at the low end; one of the two runs is under my range |
| 7. News chrF and COMET down | COMET down in both runs, chrF not clear | Half right |
| 8. The coding model within 0.5 chrF on both sets | -0.1 and -0.1 | Right |

## How I read it

**The training loss said the opposite of the test.** With five pairs it fell from 0.20 to 0.0007, which looks like success, while the translations got worse. The
base model was already good, so there was little for five sentences to teach and something to lose.

**It learned the examples' punctuation.** I noticed this while reading the worst answers, so it is an explanation found afterwards and not a forecast. Two of the five
Spanish sentences are exclamations, and one of them translates "Let's try something.", which isn't. Afterwards the model exclaimed in 76 of the 464 everyday
translations whose English has no exclamation mark, and in 34 of 495 from the news. The untrained model did so in 0 and 1. That is not the whole loss: the other
sentences got worse on average too.

**More data helped where it was like the test, and hurt where it wasn't.** The 4,096 pairs average 7 words; the news sentences average 21. News translations came out 4% shorter, and
the ones I read were more literal. chrF, which compares letters, missed the drop that COMET saw. I had said beforehand that COMET decides when they disagree,
following [Kocmi et al. (2021)](https://aclanthology.org/2021.wmt-1.57.pdf).

**The coding model translates as before.** So its 20 steps of coding didn't damage this. It also didn't help.

## What I would change in the recipe

Score a few hundred held-out sentences before and after, some of them unlike the training data. It took cents here, and it's the only thing that showed the five-pair run
making the model worse. The recipe is meant as a first example and claims no quality gain, so this is a suggestion for what comes next.

## What this doesn't show

One language pair, one learning rate, and one run on the five pairs. COMET is a model's judgement; no Spanish speaker has rated these.
