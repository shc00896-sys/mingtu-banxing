"""Audit predictions frozen before fresh audio collection; never retrain here."""
import argparse
import hashlib
import json
import statistics
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tts.duration import DEFAULT_MODEL


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(rows, predictions):
    errors = [abs(p-r['duration_s']) for r, p in zip(rows, predictions)]
    return {'count': len(rows), 'mae_s': statistics.mean(errors),
            'rmse_s': (statistics.mean(e*e for e in errors))**.5,
            'mape': statistics.mean(e/r['duration_s'] for e, r in zip(errors, rows))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    args = p.parse_args()
    root = args.root
    frozen = json.loads((root/'fresh-test/frozen.json').read_text(encoding='utf-8'))
    for path, key in [(DEFAULT_MODEL, 'model_sha256'), (ROOT/'tts/duration.py', 'prediction_code_sha256'),
                      (root/'fresh-test/cases.jsonl', 'cases_sha256'),
                      (root/'fresh-test/predictions-before-audio.jsonl', 'predictions_sha256')]:
        assert sha(path) == frozen[key], str(path)
    measured = [json.loads(x) for x in (root/'fresh-audio/measurements.jsonl').read_text(encoding='utf-8').splitlines()]
    guesses = [json.loads(x) for x in (root/'fresh-test/predictions-before-audio.jsonl').read_text(encoding='utf-8').splitlines()]
    lookup = {(r['id'], r['scale']): r for r in guesses}
    assert len(measured) == len(lookup) == len(guesses) == 90
    assert len({(r['id'], r['scale']) for r in measured}) == 90
    original = [json.loads(x) for x in (root/'corpus.jsonl').read_text(encoding='utf-8').splitlines()]
    assert not {r['text'] for r in original} & {r['text'] for r in measured}
    for r in measured:
        audio = root/'fresh-audio'/r['audio']
        assert sha(audio) == r['sha256']
        with wave.open(str(audio)) as w:
            assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 22050)
            assert w.getnframes() == r['frames']
            r['duration_s'] = w.getnframes()/w.getframerate()
    model = json.loads(DEFAULT_MODEL.read_text(encoding='utf-8'))
    b, a = model['character_baseline_coefficients']
    report = {'scope': '30 fresh authored texts, three scales; desktop generated audio duration only',
              'frozen': frozen, 'wavs_verified': 90, 'text_overlap_with_original': 0,
              'test_unit': 'text; three correlated rate variants per text',
              'metrics': {}, 'by_task': {}, 'human_participants': 0,
              'human_clarity': None, 'pi_new_optimization_tested': False}
    for name in ['character_linear', 'residual_mlp']:
        pred = [(max(.04, b+a*sum(c.isalnum() for c in r['text']))*r['scale']
                 if name == 'character_linear' else lookup[r['id'], r['scale']]['predicted_duration_s']) for r in measured]
        report['metrics'][name] = metrics(measured, pred)
        report['by_task'][name] = {}
        for kind in sorted({r['task_type'] for r in measured}):
            indexes = [i for i, r in enumerate(measured) if r['task_type'] == kind]
            report['by_task'][name][kind] = metrics([measured[i] for i in indexes], [pred[i] for i in indexes])
    report['mae_relative_reduction'] = 1-report['metrics']['residual_mlp']['mae_s']/report['metrics']['character_linear']['mae_s']
    report['validation_margin_coverage_on_fresh_whole_text'] = sum(r['duration_s'] <= lookup[r['id'], r['scale']]['upper_s'] for r in measured)/90
    (root/'fresh-test/audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
