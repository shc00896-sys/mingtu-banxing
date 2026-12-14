import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"correction"))
import copy,unittest
from unittest.mock import patch
import correction
from correction import propose
from adapter import build_request
from bundle import event,worker

class Contract(unittest.TestCase):
    def test_explicit_enable(self):
        e=event("list","u1","加上手鸡")
        p=propose(e["text"],[])
        self.assertEqual(build_request(e,p),dict(session_id="list",turn_id="u1",status="ok",text="加上手鸡"))
        self.assertEqual(build_request(e,p,offer=True)["candidates"],["加上手机"])
        self.assertEqual(p["scored_text"],"加上手鸡")
    def test_no_mutation(self):
        e=event("list","u1","添加手鸡")
        e["perception"]={"valid":True}
        st=["报纸"];old=copy.deepcopy((e,st))
        p=propose(e["text"],st)
        wire=build_request(e,p,offer=True)
        self.assertEqual(old,(e,st))
        self.assertEqual(wire["perception"],e["perception"])
        self.assertEqual(wire["text"],e["text"])
    def test_status_gate(self):
        for st in ("timeout","too_short","empty","error","no_speech"):
            e=event("s","t","添加手鸡",st);e["partial_text"]="确认"
            p=build_request(e,propose(e["text"]),offer=True)
            self.assertEqual(p["text"],"")
            self.assertNotIn("candidates",p)
            self.assertNotIn("partial_text",p)
            self.assertNotEqual(p["status"],"ok")
    def test_nonturn(self):
        for k in ("wake","wake_reject","calibration","no_wake","prewake"):
            self.assertIsNone(build_request({"event":k}))
    def test_missing_id(self):
        with self.assertRaises(ValueError):build_request(event("s","","确认"))
    def test_mismatch(self):
        with self.assertRaises(ValueError):
            build_request(event("s","1","新的"),propose("旧的"),offer=True)
    def test_pending(self):
        self.assertEqual(propose("添加手鸡",[],pending=True)["candidates"],[])
        self.assertNotIn("candidates",build_request(event("s","1","添加手鸡"),propose("添加手鸡",[]),
                                                      offer=True,pending=True))
    def test_caps(self):
        e=event("s","1","原文")
        self.assertEqual(build_request(e,dict(raw_text="原文",candidates=["原文","备选","备选"]),
                                       offer=True)["candidates"],["备选"])
        with self.assertRaises(ValueError):
            build_request(e,dict(raw_text="原文",candidates=["甲","乙","丙","丁"]),offer=True)
    def test_no_delivery(self):
        e=event("s","1","文本");e["deliver_to_d"]=False
        self.assertNotEqual(build_request(e)["status"],"ok")
        e["deliver_to_d"]=True;e["d_status"]="timeout"
        self.assertEqual(build_request(e)["status"],"timeout")
    def test_no_score_loss(self):
        with self.assertRaises(ValueError):
            build_request(event("s","1","原文"),dict(raw_text="原文",scored_text="另一个",candidates=["建议"]),offer=True)
    def test_no_dict_leakage(self):
        with patch.object(correction,"pronunciations",side_effect=AssertionError("DICT read phonemes")):
            propose("添加层压纸",object(),"DICT")
        self.assertEqual(propose("将冒子换成背包",["帽子"],"NOCTX"),
                         propose("将冒子换成背包",object(),"NOCTX"))
    def test_context_old(self):
        self.assertEqual(propose("把冒子换成雨衣",["帽子"])["scored_text"],"把帽子换成雨衣")
        self.assertEqual(propose("把冒子换成雨衣",["冒子"])["candidates"],[])
    def test_boundary(self):
        for raw in ("把冒子换成雨衣？","如何给我添加手鸡","请不要添加手鸡","她说添加手鸡","添加盲文版",
                    "添加手鸡和纸巾","「添加手鸡」","确认","算了","","加上"+"一"*100):
            self.assertEqual(propose(raw,[])["candidates"],[],raw)
    def test_fresh_worker(self):
        for mode in ("DICT","NOCTX","FULL"):
            with worker(mode) as ask:
                for raw in ("给我件个旅行清单","把冒子换成口罩","请添加遮阳伞"):
                    v,n=ask(raw,["帽子"])
                    self.assertEqual(v,propose(raw,["帽子"],mode))
                    self.assertGreaterEqual(n,0)
    def test_text_invariants(self):
        for atom in ("京","手机","手鸡","纸巾","遮阳伞","雨衣","便携式放大镜","42","助盲犬"):
            for spec in ("添加{}","把{}加到清单里","把{}换成手杖","把纸巾换成{}"):
                text=spec.format(atom)
                for mode in ("DICT","FULL","NOCTX"):
                    p=propose(text,["纸巾"],mode)
                    a=p["candidates"]
                    self.assertNotIn(text,a); self.assertEqual(len(a),len(set(a)))
                    self.assertLessEqual(len(a),3)
                    self.assertIn(p["scored_text"],[text]+a)
                    self.assertEqual(p["raw_text"],text)
if __name__=="__main__":unittest.main(verbosity=2)
