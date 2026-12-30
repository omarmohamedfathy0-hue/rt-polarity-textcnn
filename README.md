# Movie snippet sentiment with TextCNN

This CPU experiment trains a binary classifier on short movie reviews from the Rotten Tomatoes polarity corpus. A compact PyTorch network learns phrase patterns and returns a negative and a positive score for a new snippet. The command-line prediction path loads the selected weights and vocabulary from one checkpoint.

[Training and inference](sentiment.py) · [Tests](test_sentiment.py) · [Reference metrics](reports/metrics.json)

## Results on the local corpus

A four-epoch run with seed 42 reached **65.76% test accuracy** (701 of 1,066). The selected checkpoint came from epoch 4, with 64.92% accuracy on the validation set. Both holdouts contained 533 examples per class, giving a 50% majority-class baseline.

| Actual sentiment | Predicted negative | Predicted positive |
| --- | ---: | ---: |
| Negative | 346 | 187 |
| Positive | 178 | 355 |

The local copy contained 5,331 negative lines and 5,330 positive lines. Cleaning retained 10,659 distinct, unambiguous inputs. Other editions of the corpus may differ in line count, encoding or order. The table describes one fixed split of this copy. Results on full-length reviews, other domains and repeated splits remain unmeasured.

## Reproduce the run

Use a Python 3.11 or 3.12 virtual environment and a compatible installation of PyTorch. Download the **sentence polarity dataset v1.0** by Bo Pang and Lillian Lee from the [Cornell movie review data page](https://www.cs.cornell.edu/people/pabo/movie-review-data/). Put the extracted files at `data/rt-polarity.neg` and `data/rt-polarity.pos`. Each line holds one snippet. The loader tries UTF-8 before falling back to Latin-1.

```sh
python -m pip install -r requirements.txt
python -m unittest -v test_sentiment
python sentiment.py --data data --output runs/baseline --epochs 4 --seed 42
python sentiment.py --output runs/baseline --predict "A beautifully acted film with a slow ending."
```

The training command writes `best.pt` and `metrics.json` under the chosen output directory. Use a separate directory for each experiment to retain earlier runs. The prediction command only needs the checkpoint. The tests use synthetic snippets and temporary files. No download or GPU is necessary for testing.

## How it works

1. **Normalize and deduplicate.** Lowercase the review, normalize apostrophes, then keep up to 51 tokens. Drop empty lines and inputs that carry conflicting labels. Collapse exact duplicate token sequences before splitting.
2. **Split by class.** Shuffle each label group with a seeded random generator. The reference split used 8,527 examples for training, 1,066 for validation and 1,066 for testing. The 17,170-entry vocabulary, including padding and unknown IDs, comes from the training portion alone.
3. **Learn local patterns.** A 40-dimensional embedding feeds 96 filters at each of three widths (3, 4 and 5 tokens). Max pooling ignores windows consisting only of padding. Dropout and a linear head combine 288 features into two logits.
4. **Select and evaluate.** Train with Adam and cross-entropy. Save the first checkpoint that reaches the best validation accuracy. Reload it before computing the held-out confusion matrix. Class scores use softmax and have no calibration guarantee.

Snippets with no recognized word produce an input error. Sarcasm, mixed opinions and context beyond the token limit can all lead to mistakes. Raw snippets, local checkpoints and the training vocabulary stay out of version control.

