"""Run one arm through the pinned accepted native measurement harness."""
from scripts.research import rsnn_compact_spike_e2_adapters as adapters
from scripts.research import rsnn_compact_spike_bench as original
import sys
if __name__=="__main__":
    arm=sys.argv[sys.argv.index("--arm")+1]
    if arm in ("R","C"):
        original.main()
    else:
        assert arm=="E2"
        ns,_=adapters.bench()
        ns["main"]()
