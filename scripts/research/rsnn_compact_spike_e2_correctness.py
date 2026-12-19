"""Re-exercise the accepted 210 cases, plus six controlled partial writes."""
import argparse
import json
from pathlib import Path
import torch
from scripts.research import rsnn_compact_spike_e2_adapters as adapters
from scripts.research import rsnn_compact_spike_correctness as original

def keys():
    return original.inventory()+[("write_partial",str(dt),p) for dt in original.DT for p in (0,1,2)]

def main():
    p=argparse.ArgumentParser(); p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True); a=p.parse_args()
    ns,src=adapters.correctness()
    assert ns["inventory"]()==original.inventory()
    torch.manual_seed(7654321)
    with a.out.open("x") as f:
        for key in keys():
            print("CASE",key,flush=True)
            if key[0]=="write_partial":
                dt=ns["dtype"](key[1]); pos=key[2]
                b,e2=[ns["native"](a.reference,arm,dt,ns["CONFIGS"][2],(10.,True),None,"write_partial",False,pos) for arm in ("C","E2")]
                assert b==e2
                for row in (b,e2):
                    z=row["forwards"][1]
                    assert z["error"]==["RuntimeError","private partial write"]
                    assert z["attached"]==[True]*3 and not z["regions"]
                    assert len(z["byte"])==len(z["steps"])-1 and len(z["finite"])==4*len(z["byte"])+3
                    assert z["marks"]==["loop_entry"]
                v=dict(C=b,E2=e2)
            else:
                v=ns["case"](a.reference,key)
            f.write(json.dumps(dict(key=key,result=v,sha256=original.digest(v)),allow_nan=False)+"\n")
            f.flush()
if __name__=="__main__": main()
