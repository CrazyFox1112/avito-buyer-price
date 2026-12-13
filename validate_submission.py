"""Validate Stepik CSV IDs, exact buyer substrings, and optional labeled F1."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from core import NONE, evaluate, load_data


def validate(rows, path):
    path = Path(path)
    with path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ['chat_id', 'target_price']:
            raise ValueError('Expected exactly chat_id,target_price')
        saved = list(reader)
    if any(set(row) != {'chat_id', 'target_price'} or
           not isinstance(row['chat_id'], str) or not row['chat_id'] or
           not isinstance(row['target_price'], str) or not row['target_price']
           for row in saved):
        raise ValueError('Every row must have exactly two nonempty string fields')
    ids = [row['chat_id'] for row in saved]
    expected = [row['chat_id'] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate submission IDs')
    if len(set(expected)) != len(expected):
        raise ValueError('Duplicate source IDs')
    if set(ids) != set(expected):
        raise ValueError('Submission IDs differ from source IDs')
    by_id = {row['chat_id']: row['target_price'] for row in saved}
    predictions = [by_id[row['chat_id']] for row in rows]
    for row, text in zip(rows, predictions):
        if text == NONE:
            continue
        if text != text.strip() or text.endswith('?'):
            raise ValueError('Price contains outer whitespace or final question mark')
        if not any(message['side'] is False and text in message['text']
                   for message in row['messages']):
            raise ValueError('Prediction is not an exact buyer substring')
    report = {'rows': len(saved), 'unique_ids': len(set(ids)),
              'literal_buyer_spans_checked': sum(text != NONE for text in predictions),
              'predicted_by_vertical': dict(Counter(
                  row['vertical'] for row, text in zip(rows, predictions) if text != NONE)),
              'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    if rows and 'target' in rows[0]:
        report['metric'] = evaluate(rows, predictions)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, help='Original data ZIP or directory')
    parser.add_argument('--answer', required=True)
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    parser.add_argument('--report')
    args = parser.parse_args()
    result = validate(load_data(args.data)[args.split], args.answer)
    if args.report:
        Path(args.report).write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
