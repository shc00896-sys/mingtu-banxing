"""Verify preserved task experiment metadata and every available WAV."""
import argparse
import hashlib
import json
import statistics
import wave
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify_wave(path, row):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256'], str(path)
    with wave.open(str(path)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 22050)
        assert w.getnframes() == row['frames']
        assert abs(w.getnframes()/w.getframerate()-row['duration_s']) <= .000051


def audit(root, require_all_audio=False):
    root = Path(root)
    training = [json.loads(x) for x in (root/'duration-data/measurements.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(training) == 540 and len({r['id'] for r in training}) == 180
    assert all(r['human_clarity'] is None for r in training)
    for split, expected in [('train', 300), ('validation', 120), ('test', 120)]:
        assert sum(r['split'] == split for r in training) == expected
    model = load(root/'residual-training/duration_model.json')
    assert hashlib.sha256((root/'duration-data/measurements.jsonl').read_bytes()).hexdigest() == model['measurements_sha256']
    compared = load(root/'task-evaluation/results.json')['runs']
    assert len(compared) == len({(r['case_id'], r['condition']) for r in compared}) == 120
    assert len({r['case_id'] for r in compared}) == 30
    summary = load(root/'task-evaluation/summary.json')
    assert summary['human_participants'] == 0 and summary['human_comprehension_improvement'] is None
    verified, missing, checks = 0, 0, []
    fresh = [json.loads(x) for x in (root/'fresh-audio/measurements.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(fresh) == 90
    for folder, rows in [('duration-data', training), ('fresh-audio', fresh), ('task-evaluation', compared)]:
        for r in rows:
            path = root/folder/r['audio']
            if path.is_file():
                verify_wave(path, r)
                verified += 1
            else:
                missing += 1
            if folder == 'task-evaluation':
                assert r['status'] == 'ok'
                if r['condition'].startswith('legacy'):
                    canonical = ''.join(s['text'] for s in r['segments'])
                else:
                    plan = r['prosody_plan']
                    canonical = ''.join(u['text'] for u in plan['units'])
                    assert canonical == plan['normalized_text']
                    assert r['actual_within_budget'] == (r['frames']/r['sample_rate'] <= plan['budget_s'])
                    assert r['units'][0]['start_frame'] == 0 and r['units'][-1]['end_frame'] == r['frames']
                    assert all(a['end_frame'] == b['start_frame'] for a, b in zip(r['units'], r['units'][1:]))
                    for u in r['units']:
                        assert u['model_sha256'] == model['voice_model_sha256']
                        assert u['config_sha256'] == model['voice_config_sha256']
                checks.append((r['case_id'], canonical))
    for case in {r['case_id'] for r in compared}:
        assert len({text for ident, text in checks if ident == case}) == 1
    replay = load(root/'task-evaluation/replay-results.json')['runs']
    assert len(replay) == 5
    for item in replay:
        whole, piece = item['whole'], item['piece']
        assert piece['cache_misses'] == 0 and piece['frames'] < whole['frames']
        assert piece['text'] == ''.join(u['text'] for u in whole['units'] if u['unit_id'] in item['selected_unit_ids'])
        for r in [whole, piece]:
            path = root/'task-evaluation'/r['audio']
            if path.is_file():
                verify_wave(path, r)
                verified += 1
            else:
                missing += 1
    if require_all_audio:
        assert missing == 0, f'{missing} WAVs not present'
    derived = {'scope': 'machine duration/file checks; not listener comprehension',
               'comparison_requests': 120, 'task_texts': 30, 'verified_wavs_in_this_archive': verified,
               'wavs_not_in_this_archive': missing, 'by_task': {}, 'human_participants': 0,
               'human_accuracy': None, 'pi_new_optimization_tested': False}
    for kind in sorted({r['task_type'] for r in compared}):
        derived['by_task'][kind] = {}
        for condition in summary['conditions']:
            rows = [r for r in compared if r['task_type'] == kind and r['condition'] == condition]
            derived['by_task'][kind][condition] = statistics.mean(r['duration_s'] for r in rows)
    for condition, values in summary['conditions'].items():
        rows = [r for r in compared if r['condition'] == condition]
        assert len(rows) == 30
        assert abs(statistics.mean(r['duration_s'] for r in rows)-values['mean_audio_s']) < 1e-8
    slow = {r['case_id']: r['duration_s'] for r in compared if r['condition'] == 'legacy-slow'}
    neural = [r for r in compared if r['condition'] == 'budget-neural']
    derived['neural_shorter_than_legacy_slow_cases'] = sum(r['duration_s'] < slow[r['case_id']] for r in neural)
    derived['relative_mean_playback_reduction_vs_slow'] = 1-summary['conditions']['budget-neural']['mean_audio_s']/summary['conditions']['legacy-slow']['mean_audio_s']
    unit_errors = [abs(u['predicted_duration_s']-u['measured_unit_duration_s']) for r in neural for u in r['units']]
    derived['chosen_units_duration_mae_s'] = statistics.mean(unit_errors)
    derived['chosen_units_count'] = len(unit_errors)
    derived['note'] = 'Whole-text duration validation does not establish all-scale unit calibration. These unit errors concern only chosen actions.'
    return derived


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--require-all-audio', action='store_true')
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    result = audit(a.root, a.require_all_audio)
    raw = json.dumps(result, ensure_ascii=False, indent=2)+'\n'
    if a.output:
        a.output.write_text(raw, encoding='utf-8')
    print(raw)
