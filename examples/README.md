# Worked example: sentiment in GPT-2 small

[`gpt2_sentiment.py`](gpt2_sentiment.py) runs three analyses on real data and saves the numbers in [`results/gpt2_sentiment.json`](results/gpt2_sentiment.json). Everything below comes from one run (600 SST-2 sentences, balanced, seed 0, CPU).

**Probing.** A logistic regression probe, 5-fold cross-validated, at every block:

![Probe accuracy per block](results/probe_sentiment.png)

| Pooling | Block 0 | Best block | Accuracy at best | Block 11 |
| :--- | :---: | :---: | :---: | :---: |
| mean over tokens | 73.0% | 8 | 80.5% | 77.2% |
| last token | 63.2% | 11 | 75.3% | 75.3% |

Sentiment is easiest to read from the middle of the network when you average over the sentence, and it only reaches the last token in the final blocks.

**Erasure.** On block 8, scored on 120 sentences held out from the fit (chance is 50%):

| | Held-out probe accuracy |
| :--- | :---: |
| before | 80.8% |
| after LEACE (one direction) | 50.0% |
| after INLP (19 directions) | 64.2% |

LEACE removes everything a linear probe can use by editing a single direction. INLP removes many and still leaves some signal. Held-out scoring matters here: on its own training sentences the first probe reaches 100%, but it also reaches 100% on *shuffled* labels, where held-out accuracy is 50.8%.

**Patching.** Clean prompt "The Brandenburg Gate is in the city of" (GPT-2 predicts " Berlin"), corrupted prompt "The Golden Gate Bridge is in the city of". Restoring the clean activation at block 9 on the last token recovers the " Berlin" logit fully (recovery 1.07). Early blocks matter at the landmark's name instead:

![Causal trace](results/causal_trace.png)

To reproduce, from the repository root:

```bash
pip install -e . datasets
python examples/gpt2_sentiment.py
```

The saved run took about 4 minutes on an 8-core laptop CPU. These numbers are for GPT-2 small on 600 sentences. They show the tool working on a real model and should not be read as a general claim about where sentiment lives.
