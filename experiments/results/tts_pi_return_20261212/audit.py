"""Recompute the leader's real Pi return without executing anything in the ZIP."""
import argparse
import array
import csv
import hashlib
import io
import json
import statistics
import wave
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent


def digest(raw):return hashlib.sha256(raw).hexdigest()


def audit():
    source = HERE/'source/给E岗_重读与打断_1212.zip'
    report = {'source_zip_sha256': digest(source.read_bytes()),
              'scope': 'returned Pi files and scripted controller logs; not human or physical microphone validation',
              'version_attribution': 'leader note names 22559eb; no complete device git dump',
              'human_participants': 0, 'human_clarity': None, 'physical_microphone_tested': False}
    with ZipFile(source) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(set(z.namelist())) == 18
        def rows(name):return [json.loads(x) for x in z.read(name).decode('utf-8-sig').splitlines() if x.strip()]
        def table(name):return list(csv.DictReader(io.StringIO(z.read(name).decode('utf-8-sig'),newline='')))
        def wav(name):
            raw = z.read(name)
            with wave.open(io.BytesIO(raw)) as w:
                assert (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getcomptype()) == (1,2,22050,'NONE')
                n=w.getnframes();pcm=w.readframes(n)
            assert len(pcm)==n*2 and any(pcm)
            return raw,pcm,n
        events=rows('E-results/run/events.jsonl')
        assert [r['status'] for r in events] == ['ok','ok','ok','ok','control']
        local_model=HERE.parents[2]/'tts/data/duration_model.json'
        model_sha=digest(local_model.read_bytes())
        info=json.loads(local_model.read_text(encoding='utf-8'))
        waves={}
        for r in events[:4]:
            name='E-results/run/audio/'+PurePosixPath(r['audio']).name
            raw,pcm,n=wav(name)
            assert digest(raw)==r['sha256'] and n==r['frames']
            assert abs(n/22050-r['duration_s'])<=.000051
            plan=dict(r['prosody_plan']);saved=plan.pop('plan_sha256')
            assert digest(json.dumps(plan,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode())==saved
            assert plan['duration_model_sha256']==model_sha
            assert plan['voice_model_sha256']==info['voice_model_sha256']
            assert plan['voice_config_sha256']==info['voice_config_sha256']
            assert ''.join(u['text'] for u in r['units'])==plan['normalized_text']
            assert r['units'][-1]['end_frame']==n
            waves[r['turn_id']]=(r,pcm)
        replay=[]
        for ident in ['task-02','task-04']:
            r,pcm=waves[ident]
            origin,whole=waves[r['replay_source_turn_id']]
            chosen=[u for u in origin['units'] if u['unit_id'] in r['replay_unit_ids']]
            assert len(chosen)==1 and r['cache_hits']==1 and r['cache_misses']==0
            u=chosen[0]
            assert whole[u['start_frame']*2:u['content_end_frame']*2]==pcm
            replay.append({'turn_id':ident,'text':r['text'],'total_task_ms':r['total_task_ms'],
                           'duration_s':r['duration_s'],'source_pcm_slice_identical':True})
        report['E_generation']={'device':json.loads(z.read('E-results/device.json')),
                                'valid_wavs':4,'control_only':1,'partial_replay':replay}
        e_table=table('E_局部重读.csv')
        assert len(e_table)==4
        for entry in e_table:
            r=waves[entry['轮次']][0]
            assert float(entry['任务耗时毫秒'])==r['total_task_ms']
            assert float(entry['音频时长秒'])==r['duration_s']
            assert int(entry['命中缓存段数'])==r['cache_hits']
        playback=rows('主控播放/D-events.jsonl')
        checked=[r for r in playback if r['event']=='check']
        ended=[r for r in playback if r['event']=='playback_ended']
        assert len(checked)==len(ended)==9
        assert all(r['expected']==r['actual'] and r['passed'] for r in checked)
        assert all(r['outcome']=='completed' and r['return_code']==0 for r in ended)
        report['scripted_D_playback']={'turns':9,'completed':9,'state_checks_matched':9,
                                        'dialogue_commit_reported':playback[0]['dialogue_commit'],
                                        'input':playback[0]['input'],'nine_wav_bytes_returned':False}
        stop_table=table('A_播放打断.csv')
        stop=[]
        for entry in stop_table:
            name=entry['组次']
            folder='stop-test' if entry['跳过合成队列']=='True' else 'schedule'
            rr=rows(f'主控打断/{folder}/{name}/events.jsonl')
            def one(event):
                found=[r for r in rr if r['event']==event]
                assert len(found)==1,event
                return found[0]
            control=one('control_input')['elapsed_ms']
            ack=one('control_result')['elapsed_ms']-control
            stopped=[r for r in rr if r['event']=='playback_ended' and r['outcome']=='stopped']
            assert len(stopped)==1
            process=stopped[0]['elapsed_ms']-control
            request_to_exit=stopped[0]['elapsed_ms']-one('stop_requested')['elapsed_ms']
            assert abs(process-float(entry['播放器退出毫秒']))<=.2
            assert abs(ack-float(entry['控制结果返回毫秒']))<=.2
            assert abs(one('prefetch_ended')['elapsed_ms']-control-float(entry['后台预测结束毫秒']))<=.2
            assert one('followup')['checklist']==['水杯','钥匙']
            assert [r['turn_id'] for r in rr if r['event']=='playback_started']==['pi-01','pi-03']
            assert not one('start')['capture_hardware'] and one('validated')['virtual_capture']
            stop.append({'run':name,'early_control_return':folder=='stop-test',
                         'player_exit_ms':float(entry['播放器退出毫秒']),
                         'player_exit_origin':'control_input', 'stop_requested_to_exit_ms':round(request_to_exit,3),
                         'control_result_ms':float(entry['控制结果返回毫秒'])})
        report['A_stop']={'runs':stop,'n_per_condition':3,'metric':'process exit and controller return, not acoustic latency'}
        for early,label in [(False,'queued'),(True,'early_return')]:
            group=[r for r in stop if r['early_control_return']==early]
            report['A_stop'][label]={'median_player_exit_ms':statistics.median(r['player_exit_ms'] for r in group),
                                     'median_control_result_ms':statistics.median(r['control_result_ms'] for r in group)}
        segmented=table('A_分段首播.csv')
        assert len(segmented)==6
        report['A_first_play_producer_table']={'scope':'CSV only; per-trial underlying events/audio not returned',
            'kept_original_pause_ms_reported_in_note':320,'n_per_condition':3}
        for flag,label in [('False','whole'),('True','segmented')]:
            group=[r for r in segmented if r['分段']==flag]
            report['A_first_play_producer_table'][label]={
                'median_first_play_ms':statistics.median(float(r['首播毫秒']) for r in group),
                'median_complete_ms':statistics.median(float(r['播完毫秒']) for r in group),
                'max_sampled_pss_kib':max(int(r['采样峰值PSS_KiB']) for r in group)}
        report['jsonl_events_total']=sum(len(rows(n)) for n in z.namelist() if n.endswith('.jsonl'))
        report['original_members']=[{'path':i.filename,'bytes':i.file_size,'sha256':digest(z.read(i))} for i in z.infolist()]
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--write',action='store_true');a=p.parse_args()
    result=audit();raw=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
    if a.write:(HERE/'audit.json').write_text(raw,encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='original_members'},ensure_ascii=False,indent=2))
