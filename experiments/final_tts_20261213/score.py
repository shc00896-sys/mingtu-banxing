"""Validate genuine submitted records; manual slot coding never changes listener scores."""
import argparse
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path, PurePosixPath


def submitted(paths,key):
    lookup={c['clip']:c for c in key['clips']};result=[];seen=set();forms={}
    for path in paths:
        for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():continue
            r=json.loads(line)
            if not r.get('participant_id') and not r.get('verbatim_response') and r.get('clarity_1_to_5') is None:continue
            if r.get('study_id')!=key['study_id']:raise ValueError('study mismatch')
            if not r.get('first_pass_submitted') or not r.get('first_listen_completed'):raise ValueError('first listen/response not completed')
            person=r.get('participant_id');clip=PurePosixPath(r.get('clip','')).name
            if not isinstance(person,str) or not person.strip() or len(person)>32 or clip not in lookup:raise ValueError('invalid participant or clip')
            mapping=lookup[clip]
            form,trial=r.get('form'),r.get('trial')
            if type(form) is not int or type(trial) is not int or str(form) not in key['forms'] or not 1<=trial<=len(key['forms'][str(form)]):raise ValueError('invalid assignment form or trial')
            if key['forms'][str(form)][trial-1]!=clip:raise ValueError('clip does not match assigned trial')
            if r.get('audio_sha256')!=mapping['sha256']:raise ValueError('audio mismatch')
            score=r.get('clarity_1_to_5');plays=r.get('additional_plays')
            if isinstance(score,bool) or not isinstance(score,int) or not 1<=score<=5:raise ValueError('clarity must be the listener integer 1..5')
            if isinstance(plays,bool) or not isinstance(plays,int) or not 0<=plays<=100:raise ValueError('invalid extra play count')
            if not isinstance(r.get('verbatim_response'),str):raise ValueError('response must be a literal string')
            identity=person,mapping['case_id']
            if identity in seen:raise ValueError('same participant heard the same case twice')
            seen.add(identity)
            if person in forms and forms[person]!=r.get('form'):raise ValueError('participant mixed assignment forms')
            forms[person]=r.get('form')
            result.append({**r,'clip_name':clip,**mapping})
    return result


def summarize(rows,key,coding=None):
    coding=coding or [];lookup={};cases={c['id']:c for c in key['cases']}
    for c in coding:
        identity=c['participant_id'],c['clip']
        if identity in lookup:raise ValueError('duplicate assessor coding')
        lookup[identity]=c
    valid=[]
    for r in rows:
        c=lookup.get((r['participant_id'],r['clip_name']))
        if c is not None and c.get('slot_correct') is not None:
            if c.get('verbatim_response')!=r['verbatim_response']:raise ValueError('coding does not match the preserved response')
            slots=c['slot_correct'];case=cases[r['case_id']]
            if not isinstance(slots,list) or len(slots)!=len(case['targets']) or any(type(x) is not bool for x in slots):raise ValueError('invalid manually coded slots')
            if cases[r['case_id']]['ordered'] and type(c.get('order_correct')) is not bool:raise ValueError('order coding required')
            extra=c.get('extra_items')
            if type(extra) is not int or extra<0:raise ValueError('extra item coding required')
            r={**r,'slot_recall':sum(slots)/len(slots),'case_exact':all(slots) and (not case['ordered'] or c['order_correct']) and extra==0}
        valid.append(r)
    result={'study_id':key['study_id'],'status':'not_measured' if not rows else 'measured' if all('slot_recall' in r for r in valid) else 'needs_manual_slot_coding',
            'participants':len({r['participant_id'] for r in rows}),'submitted_trials':len(rows),
            'coding_rule':'assessor marks key slots from preserved verbatim responses; clarity is never inferred',
            'conditions':{},'participant_condition_means':[]}
    for condition in key['conditions']:
        group=[r for r in valid if r['condition']==condition];coded=[r for r in group if 'slot_recall' in r]
        complete=bool(group) and len(coded)==len(group)
        by_person=defaultdict(list)
        for r in group:by_person[r['participant_id']].append(r)
        person_means=[]
        for person,rr in by_person.items():
            value=statistics.mean(r['slot_recall'] for r in rr) if all('slot_recall' in r for r in rr) else None
            result['participant_condition_means'].append({'participant_id':person,'condition':condition,'trials':len(rr),'slot_recall':value})
            if value is not None:person_means.append(value)
        result['conditions'][condition]={'trials':len(group),'participants':len(by_person),'coded_trials':len(coded),
             'participant_macro_slot_recall':statistics.mean(person_means) if complete else None,
             'case_exact_rate':statistics.mean(r['case_exact'] for r in coded) if complete else None,
             'clarity_mean':statistics.mean(r['clarity_1_to_5'] for r in group) if group else None,
             'mean_additional_plays':statistics.mean(r['additional_plays'] for r in group) if group else None}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('responses',nargs='+',type=Path)
    p.add_argument('--key',required=True,type=Path);p.add_argument('--coding',type=Path);p.add_argument('--prepare-coding',type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();key=json.loads(a.key.read_text(encoding='utf-8'));rows=submitted(a.responses,key)
    cases={c['id']:c for c in key['cases']}
    if a.prepare_coding:
        with a.prepare_coding.open('x',encoding='utf-8',newline='\n') as f:
            for r in rows:
                f.write(json.dumps({'study_id':key['study_id'],'participant_id':r['participant_id'],'clip':r['clip_name'],
                    'verbatim_response':r['verbatim_response'],'targets':cases[r['case_id']]['targets'],
                    'slot_correct':None,'order_correct':None,'extra_items':None,'notes':''},ensure_ascii=False)+'\n')
    coding=[json.loads(x) for x in a.coding.read_text(encoding='utf-8').splitlines() if x] if a.coding else []
    for c in coding:
        if c.get('study_id')!=key['study_id']:raise ValueError('coding study mismatch')
    result=summarize(rows,key,coding)
    result['response_files_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in a.responses}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
