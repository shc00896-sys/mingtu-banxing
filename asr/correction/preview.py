"""Offline preview. Run with Python 3.10+, no site packages needed."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import argparse,json
from correction import propose
from adapter import build_request

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--text",default="添加水北")
    p.add_argument("--items",default="[]",help="JSON array or null; alternative: --item 水杯")
    p.add_argument("--item",action="append",help="repeat for more than one current item")
    p.add_argument("--mode",choices=("DICT","FULL","NOCTX"),default="FULL")
    p.add_argument("--offer",action="store_true",help="preview candidate transmission without running D")
    p.add_argument("--pending",action="store_true")
    a=p.parse_args()
    roster=a.item if a.item is not None else json.loads(a.items)
    suggestion=propose(a.text,roster,a.mode,pending=a.pending)
    event=dict(event="turn",session_id="demo",turn_id="demo-1",text=a.text,status="ok",deliver_to_d=True)
    print(json.dumps(dict(diagnostic=suggestion,
       preview_only=build_request(event,suggestion,offer=a.offer,pending=a.pending)),ensure_ascii=False,indent=2))
if __name__=="__main__":main()
