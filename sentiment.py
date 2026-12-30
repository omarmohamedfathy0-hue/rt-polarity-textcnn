"""Train, evaluate and reuse a compact CPU TextCNN for RT-polarity snippets."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

LABELS = ('negative', 'positive')
WIDTH = 51


def tokenize(text):
    return tuple(re.findall(r"\w+(?:'\w+)?", text.lower().replace('’', "'"))[:WIDTH])


def read_reviews(root):
    """Deduplicate model inputs and exclude any with conflicting labels."""
    labels = {}
    raw_counts = {}
    for label, suffix in enumerate(('neg', 'pos')):
        content = (root / ('rt-polarity.' + suffix)).read_bytes()
        try:
            lines = content.decode('utf-8-sig').splitlines()
        except UnicodeDecodeError:
            lines = content.decode('latin-1').splitlines()
        raw_counts[suffix] = len(lines)
        for line in lines:
            words = tokenize(line)
            if words:
                labels.setdefault(words, set()).add(label)
    examples = [(words, min(values)) for words, values in labels.items() if len(values) == 1]
    return examples, raw_counts


def partition(examples, seed):
    rng = random.Random(seed)
    train, val, test = [], [], []
    for label in range(2):
        group = [row for row in examples if row[1] == label]
        if len(group) < 3:
            raise ValueError('Provide at least three distinct examples per class.')
        rng.shuffle(group)
        size = max(1, round(0.1 * len(group)))
        test.extend(group[:size])
        val.extend(group[size:2 * size])
        train.extend(group[2 * size:])
    return train, val, test


def vocabulary(train):
    words = Counter(word for tokens, _ in train for word in tokens)
    return {'<pad>': 0, '<unk>': 1, **{w: i for i, w in enumerate(sorted(words), 2)}}


def encode(words, vocab):
    indices = [vocab.get(w, 1) for w in words[:WIDTH]]
    return indices + [0] * (WIDTH - len(indices))


def batches(rows, vocab, shuffle=False):
    inputs = torch.tensor([encode(words, vocab) for words, _ in rows], dtype=torch.long)
    labels = torch.tensor([label for _, label in rows], dtype=torch.long)
    return DataLoader(TensorDataset(inputs, labels), batch_size=64, shuffle=shuffle)


class TextCNN(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 40, padding_idx=0)
        self.filters = nn.ModuleList(nn.Conv1d(40, 96, k) for k in (3, 4, 5))
        self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(288, 2))

    def forward(self, ids):
        vectors = self.embedding(ids).transpose(1, 2)
        pooled = []
        for conv in self.filters:
            features = conv(vectors).relu()
            # Suppress convolution bias in windows consisting entirely of padding.
            padding = ids[:, None, :features.shape[2]].eq(0)
            pooled.append(features.masked_fill(padding, 0).amax(2))
        return self.head(torch.cat(pooled, 1))


@torch.inference_mode()
def evaluate(model, loader):
    model.eval()
    matrix = torch.zeros((2, 2), dtype=torch.long)
    for features, labels in loader:
        predicted = model(features).argmax(1)
        matrix += torch.bincount(labels * 2 + predicted, minlength=4).view(2, 2)
    return matrix.trace().item() / matrix.sum().item(), matrix.tolist()


def load_model(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    vocab = state['vocab']
    if state['labels'] != LABELS or state['max_length'] != WIDTH:
        raise ValueError('This model has an incompatible vocabulary format or label order.')
    model = TextCNN(len(vocab))
    model.load_state_dict(state['weights'])
    return model.eval(), vocab


def train_model(root, output, epochs=4, seed=42):
    if epochs < 1:
        raise ValueError('Use at least one epoch.')
    torch.manual_seed(seed)
    examples, counts = read_reviews(root)
    train, val, test = partition(examples, seed)
    vocab = vocabulary(train)
    train_loader = batches(train, vocab, shuffle=True)
    val_loader = batches(val, vocab)
    model = TextCNN(len(vocab))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=3e-5)
    criterion = nn.CrossEntropyLoss()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / 'best.pt'
    history, best = [], -1
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for features, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), labels)
            if not torch.isfinite(loss):
                raise FloatingPointError('Training produced a non-finite loss.')
            loss.backward()
            optimizer.step()
            total += loss.item() * len(labels)
        score, _ = evaluate(model, val_loader)
        history.append(dict(epoch=epoch, loss=total / len(train), validation_accuracy=score))
        print(f'Epoch {epoch} | train loss {total / len(train):.4f} | validation {score:.2%}')
        if score > best:
            best, selected = score, epoch
            torch.save(dict(weights=model.state_dict(), vocab=vocab, max_length=WIDTH,
                            labels=LABELS, epoch=epoch), checkpoint)
    model, vocab = load_model(checkpoint)
    accuracy, confusion = evaluate(model, batches(test, vocab))
    result = dict(seed=seed, input_lines=counts, examples=len(examples),
                  split_sizes=dict(train=len(train), validation=len(val), test=len(test)),
                  vocabulary_size=len(vocab), history=history, best_epoch=selected,
                  test_accuracy=accuracy, labels=LABELS, confusion=confusion)
    (output / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f'Selected epoch {selected} | held-out accuracy {accuracy:.2%}')
    return result


@torch.inference_mode()
def predict(model, vocab, text):
    words = tokenize(text)
    if not words or not any(word in vocab for word in words):
        raise ValueError('Enter a review containing at least one recognized word.')
    scores = model(torch.tensor([encode(words, vocab)])).softmax(1)[0]
    if not torch.isfinite(scores).all():
        raise ValueError('Invalid model scores. Check your checkpoint.')
    return dict(zip(LABELS, scores.tolist(), strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('runs'))
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--predict', metavar='REVIEW')
    args = parser.parse_args()
    torch.set_num_threads(min(2, torch.get_num_threads()))
    try:
        if args.predict is None:
            train_model(args.data, args.output, args.epochs, args.seed)
        else:
            model, vocab = load_model(args.output / 'best.pt')
            print(json.dumps(predict(model, vocab, args.predict), indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
