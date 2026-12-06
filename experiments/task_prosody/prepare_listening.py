"""Prepare blank counterbalanced listening forms; no listener results are created."""
import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path

CONDITIONS = ['legacy-normal', 'legacy-slow', 'semantic-normal', 'budget-neural']


def assignments(cases, seed=20261206):
    """One version per text per form; four forms cover all text/condition pairs."""
    forms = []
    for f in range(4):
        rows = [{'case_id': c['id'], 'condition': CONDITIONS[(i+f) % 4]} for i, c in enumerate(cases)]
        random.Random(seed+f).shuffle(rows)
        forms.append(rows)
    return forms


def prepare(cases_path, results_path, output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('output must be new or empty')
    cases = [json.loads(x) for x in Path(cases_path).read_text(encoding='utf-8').splitlines() if x]
    if len(cases) != 30 or len({r['id'] for r in cases}) != 30:
        raise ValueError('expected 30 unique task cases')
    raw = Path(results_path).read_bytes()
    results = json.loads(raw)
    study_id = 'task-'+hashlib.sha256(raw).hexdigest()[:16]
    runs = {(r['case_id'], r['condition']): r for r in results['runs']}
    if len(runs) != 120 or len(results['runs']) != 120:
        raise ValueError('expected four complete conditions')
    public, private = output/'public', output/'private'
    (public/'audio').mkdir(parents=True)
    private.mkdir()
    # Opaque file names and independently shuffled presentation orders.
    pairs = list(runs)
    random.Random(20261226).shuffle(pairs)
    names, key = {}, []
    for i, pair in enumerate(pairs, 1):
        run = runs[pair]
        source = Path(results_path).parent/run['audio']
        if hashlib.sha256(source.read_bytes()).hexdigest() != run['sha256']:
            raise ValueError('comparison audio hash mismatch')
        name = f'clip-{i:03d}.wav'
        shutil.copyfile(source, public/'audio'/name)
        names[pair] = name
        key.append({'clip': name, 'case_id': pair[0], 'condition': pair[1], 'sha256': run['sha256']})
    by_id = {c['id']: c for c in cases}
    for i, form in enumerate(assignments(cases), 1):
        rows = []
        for n, item in enumerate(form, 1):
            case = by_id[item['case_id']]
            rows.append({'study_id': study_id, 'form': i, 'trial': n, 'participant_id': '',
                         'clip': 'audio/'+names[item['case_id'], item['condition']],
                         'question': case['question'], 'verbatim_response': '',
                         'clarity_1_to_5': None, 'additional_plays': None, 'notes': ''})
        (public/f'form-{i}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows), encoding='utf-8')
    (private/'answer-key.json').write_text(json.dumps({'study_id': study_id, 'clips': key, 'cases': cases}, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    summary = {'study_id': study_id, 'status': 'prepared_only', 'forms': 4, 'trials_per_form': 30,
               'unique_texts_per_form': 30, 'conditions_per_text_across_four_forms': 4,
               'participants_completed': 0, 'recall_accuracy': None, 'clarity_mean': None}
    (public/'status.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    (public/'操作说明.txt').write_text(
        '这是待开展的真人听测材料，目前参与者为0，结果为空。\n'
        '每人分配一份form，按行顺序播放对应音频，同一个人不要做其他form，以免记住答案。\n'
        '先播放一次，再按问题复述；逐字记录在verbatim_response，禁止改成标准答案。\n'
        '清晰度由本人填1至5分：1很难听清、2较难、3一般、4较清楚、5很清楚。\n'
        'additional_plays记录额外重放次数；首遍复述完成后才能重放并另记情况。\n'
        'participant_id使用匿名编号；保持study_id、clip和trial不变。\n'
        '四份form循环分配；建议先招募8至12人做预实验，并报告实际人数和人群。\n'
        '普通同学试测只能代表该批参与者，不能写成视障用户验证。\n'
        '本材料只含虚构测试情境，不能据此办理真实业务或拨打示例号码。\n'
        '真人填完再由评测者按私有答案核对数字完整性、项目遗漏、顺序及条件否定；\n'
        '清晰度保留本人原评分，不能按准确率换算。未填、未听和退出需要保留缺失记录。\n', encoding='utf-8')
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases', required=True, type=Path)
    p.add_argument('--results', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    print(json.dumps(prepare(a.cases, a.results, a.output), ensure_ascii=False))


if __name__ == '__main__':
    main()
