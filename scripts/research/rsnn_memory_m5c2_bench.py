"""M5c.2: native two-batch measurements using unchanged M4b observation machinery."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from scripts.research import rsnn_memory_m4b_probe as memory_probe
from scripts.research import rsnn_memory_m4b_timing as timing_probe
from scripts.research.rsnn_memory_m5c2_static import blob, verify, reference_namespace, PRODUCTION
from scripts.tests.test_rsnn_memory_m1 import freeze
from scripts.tests.test_rsnn_rng_contract import global_state
from utils import train_snn as training

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mode",choices=("bellec","frenkel"),required=True)
    p.add_argument("--arm",choices=("R","G"),required=True)
    p.add_argument("--protocol",choices=("memory","lightweight","diagnostic"),required=True)
    p.add_argument("--round",type=int,required=True)
    a=p.parse_args()
    assert a.round in (1,2,3) if a.protocol=="lightweight" else a.round==0
    verify(a.reference)
    source=a.reference.read_text() if a.arm=="R" else Path(PRODUCTION).read_text()
    fn=reference_namespace(a.reference)["grads_batch"] if a.arm=="R" else training.grads_batch
    module=memory_probe if a.protocol=="memory" else timing_probe
    # Both arms use the already accepted M4b ownership route. The historical
    # word 'candidate' below selects those observers, not the eligibility arm.
    def verified(path,arm):
        assert path==a.reference and arm=="candidate"
        return source
    argv=[sys.argv[0],"--reference",str(a.reference),"--out",str(a.out),
          "--mode",a.mode,"--arm","candidate"]
    if a.protocol!="memory":
        argv+=["--protocol",a.protocol]
    guard=training._can_reuse_eprop_clamp_result
    decisions=[]
    def qualify(*args,**kwargs):
        value=guard(*args,**kwargs)
        decisions.append(value)
        return value
    # Identical ambient RNG initialization in every fresh process; native
    # explicit initialization/noise streams remain untouched.
    torch.manual_seed(7654321)
    before=freeze(global_state("cuda:0"))
    with patch.object(module,"verified_source",verified),patch.object(training,"grads_batch",fn),patch.object(sys,"argv",argv):
        if a.protocol=="memory":
            # One batch-level observation, no additional tensor retention.
            with patch.object(training,"_can_reuse_eprop_clamp_result",qualify):
                module.main()
            assert decisions==([True,True] if a.arm=="G" else [])
        else:
            module.main()
    after=freeze(global_state("cuda:0"))
    assert before==after
    row=json.loads(a.out.read_text())
    assert row["arm"]=="candidate" and row["mode"]==a.mode
    row.update(arm=a.arm,protocol=a.protocol,round=a.round,source_blob=blob(source),
               observer_route="M4b accepted candidate ownership in both arms",
               global_rng_before=before,global_rng_after=after)
    if a.protocol=="memory":
        row["qualification_decisions"]=decisions
    a.out.write_text(json.dumps(row,indent=2,allow_nan=False)+"\n")
    print("PASS native M5c.2",a.protocol,a.mode,a.arm,a.round,flush=True)

if __name__=="__main__":
    main()
