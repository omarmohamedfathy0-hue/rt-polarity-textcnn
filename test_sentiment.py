"""Offline tests with synthetic sentences and per-test temporary folders."""
from pathlib import Path
import tempfile
import unittest
import torch

import sentiment as s


class TextTests(unittest.TestCase):
    def test_normalization_and_exclusion(self):
        self.assertEqual(s.tokenize("It’s... OK!"), ("it's", 'ok'))
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            (data / 'rt-polarity.neg').write_text('Bad!\nbad\nSame\n...\n', encoding='utf-8')
            (data / 'rt-polarity.pos').write_text('GOOD!\nsame?\n', encoding='utf-8')
            rows, counts = s.read_reviews(data)
            self.assertEqual(counts, {'neg': 4, 'pos': 2})
            self.assertEqual(rows, [(('bad',), 0), (('good',), 1)])
            with self.assertRaises(ValueError):
                s.partition(rows, 42)

    def test_no_split_overlap_or_leaked_vocabulary(self):
        rows = [((str(i),), i % 2) for i in range(50)]
        train, val, test = s.partition(rows, seed=42)
        self.assertEqual((train, val, test), s.partition(rows, seed=42))
        self.assertEqual(len(set(train + val + test)), len(rows))
        self.assertEqual(len(train + val + test), len(rows))
        vocab = s.vocabulary(train)
        for words, _ in val + test:
            self.assertEqual(s.encode(words, vocab)[:2], [1, 0])
        self.assertEqual(len(s.encode(['x'] * 100, vocab)), s.WIDTH)

    def test_train_restore_predict(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            for label, word in [('pos', 'lovely'), ('neg', 'boring')]:
                reviews = '\n'.join(f'{word} film number {i}' for i in range(12))
                (data / ('rt-polarity.' + label)).write_text(reviews, encoding='utf-8')
            result = s.train_model(data, data / 'runs', epochs=1)
            self.assertEqual(sum(map(sum, result['confusion'])), result['split_sizes']['test'])
            self.assertEqual(result['best_epoch'], 1)
            self.assertTrue((data / 'runs/metrics.json').is_file())
            model, vocab = s.load_model(data / 'runs/best.pt')
            self.assertFalse(model.training)
            scores = s.predict(model, vocab, 'A lovely film')
            self.assertAlmostEqual(sum(scores.values()), 1.0, places=6)
            self.assertEqual(tuple(scores), s.LABELS)
            for message in ('', '???', 'unrecognizedwords'):
                with self.assertRaises(ValueError):
                    s.predict(model, vocab, message)


if __name__ == '__main__':
    unittest.main()
