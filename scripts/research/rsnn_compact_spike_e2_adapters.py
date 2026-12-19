"""Exact reversible isolated adapters to the accepted C scientific harnesses."""
from scripts.research import rsnn_compact_spike_e2_core as e
from scripts.research import rsnn_compact_spike_correctness as original_correctness
from scripts.research import rsnn_compact_spike_bench as original_bench

CORRECT_EDITS=[
    ("from scripts.research import rsnn_compact_spike_core as c", "from scripts.research import rsnn_compact_spike_e2_core as c"),
    ("        if label==\"activation\": assert args==(arm==\"C\",True)", "        if label==\"activation\": assert args==(arm!=\"R\",True)"),
    ("            if (f==\"publish_ref\" and mark==([\"scan_accepted\"] if arm==\"C\" else [\"checks_accepted\"])", "            if (f==\"publish_ref\" and mark==([\"scan_accepted\"] if arm!=\"R\" else [\"checks_accepted\"])"),
    ("            elif arm==\"C\" and f in (*BAD,\"scan\"): want=[\"FloatingPointError\",c.ERROR]", "            elif arm!=\"R\" and f in (*BAD,\"scan\"): want=[\"FloatingPointError\",c.ERROR]"),
    ("            elif arm==\"C\" and f==\"materialize\": want=[\"RuntimeError\",\"materialization fault\"]", "            elif arm!=\"R\" and f==\"materialize\": want=[\"RuntimeError\",\"materialization fault\"]"),
    ("                want=[\"RuntimeError\",c.META if arm==\"C\" else \"Unexpected direct hidden history observation layout, shape or dtype\"]", "                want=[\"RuntimeError\",c.META if arm!=\"R\" else \"Unexpected direct hidden history observation layout, shape or dtype\"]"),
    ("            if f==\"materialize\" and arm==\"C\": assert attached==[False,False,False]", "            if f==\"materialize\" and arm!=\"R\": assert attached==[False,False,False]"),
    ("                assert result[0] is (state[\"materialized\"]() if arm==\"C\" else state[\"targets\"][1]())", "                assert result[0] is (state[\"materialized\"]() if arm!=\"R\" else state[\"targets\"][1]())"),
    ("                if arm==\"C\":", "                if arm!=\"R\":"),
    ("    assert any(v[0] for v in fn.decisions)==(arm==\"C\" and positive)", "    assert any(v[0] for v in fn.decisions)==(arm!=\"R\" and positive)"),
    ("        assert all(v[0]==(arm==\"C\" and v[1]) for v in fn.decisions)", "        assert all(v[0]==(arm!=\"R\" and v[1]) for v in fn.decisions)"),
    ("    def byte(dst,t,v,dt0):", "    def byte(dst,t,v,dt0,local=None):"),
    ("        c.write(dst,t,v,dt0)", "        c.write(dst,t,v,dt0,local)"),
    ("\n        a,b=[native(ref,arm,dt,config,noise,shape,fault,group==\"oracle\",v[2] if group==\"fault\" else 1) for arm in c.ARMS]\n", "\n        a,b,e2=[native(ref,arm,dt,config,noise,shape,fault,group==\"oracle\",v[2] if group==\"fault\" else 1) for arm in c.ARMS]\n"),
    ("\n        return dict(R=a,C=b)\n", "\n        return dict(R=a,C=b,E2=e2)\n"),
    ("\n        a,b=[excluded_direct(ref,arm,*v) for arm in c.ARMS]\n", "\n        a,b,e2=[excluded_direct(ref,arm,*v) for arm in c.ARMS]\n"),
    ("\n        a,b=[excluded_network(ref,arm,*v) for arm in c.ARMS]\n", "\n        a,b,e2=[excluded_network(ref,arm,*v) for arm in c.ARMS]\n"),
    ("\n        a,b=[replay(ref,arm,d,t,m,r,k,f) for arm in c.ARMS]\n", "\n        a,b,e2=[replay(ref,arm,d,t,m,r,k,f) for arm in c.ARMS]\n"),
    ("\n    return dict(R=a,C=b)\n", "\n    return dict(R=a,C=b,E2=e2)\n"),
    ("        compare_native(a,b,fault)", "        compare_native(a,b,fault)\n        compare_native(a,e2,fault)\n        assert b==e2"),
    ("    assert a[\"science\"]==b[\"science\"]", "    assert a[\"science\"]==b[\"science\"]==e2[\"science\"]\n    assert b==e2"),
    ("        c.write(dst,t,v,dt0,local)", "        if state[\"fault\"]==\"write_partial\" and t==fault_t:\n            dst[0,t,0]=2\n            raise RuntimeError(\"private partial write\")\n        if arm==\"E2\":\n            assert type(local) is tuple and len(local)==3\n            if t==0:\n                assert all(v.shape==torch.Size([]) and v.dtype==torch.uint8 and v.device==dst.device for v in local)\n                state[\"constant_refs\"]=[weakref.ref(v) for v in local]\n            else:\n                assert all(v is r() for v,r in zip(local,state[\"constant_refs\"]))\n            c.write(dst,t,v,dt0,local)\n        else:\n            assert local is None and arm==\"C\"\n            c.reference_write(dst,t,v,dt0)"),
    ("            elif f==\"late\": want=[\"RuntimeError\",\"late draw\"]", "            elif f==\"late\": want=[\"RuntimeError\",\"late draw\"]\n            elif f==\"write_partial\": want=[\"RuntimeError\",\"private partial write\"]"),
    ("            if f not in (\"late\",\"shape\",\"dtype\",\"layout\",\"device\"):", "            if f not in (\"late\",\"shape\",\"dtype\",\"layout\",\"device\",\"write_partial\"):"),
    ("fault_t+1 if f in (\"shape\",\"dtype\",\"layout\",\"device\") else T", "fault_t+1 if f in (\"shape\",\"dtype\",\"layout\",\"device\",\"write_partial\") else T"),
    ("            if label==\"compact_released\": assert state[\"compact\"]() is None", "            if label==\"loop_complete\" and arm==\"E2\":\n                assert all(r() is None for r in state[\"constant_refs\"])\n            if label==\"compact_released\": assert state[\"compact\"]() is None"),
]
BENCH_EDITS=[
    ("from scripts.research import rsnn_compact_spike_core as c", "from scripts.research import rsnn_compact_spike_e2_core as c"),
    ("    new=\"        assert observer.hidden_writes==\"+(\"T\" if arm==\"C\" else \"2*T\")+\"  # actual FP writer calls\"", "    new=\"        assert observer.hidden_writes==\"+(\"T\" if arm!=\"R\" else \"2*T\")+\"  # actual FP writer calls\""),
    ("            assert args==(self.arm==\"C\",True)", "            assert args==(self.arm!=\"R\",True)"),
    ("            if self.arm==\"C\" and label==\"loop_entry\":", "            if self.arm!=\"R\" and label==\"loop_entry\":"),
    ("            if self.arm==\"C\" and label==\"materialized\":", "            if self.arm!=\"R\" and label==\"materialized\":"),
    ("            if self.arm==\"C\" and label in (\"compact_released\",\"returning\"):", "            if self.arm!=\"R\" and label in (\"compact_released\",\"returning\"):"),
    ("                  byte_write=observer.byte if a.protocol==\"memory\" and a.arm==\"C\" else None,", "                  byte_write=observer.byte if a.protocol==\"memory\" and a.arm!=\"R\" else None,"),
    ("                  scan=observer.scan if a.protocol==\"memory\" and a.arm==\"C\" else None)", "                  scan=observer.scan if a.protocol==\"memory\" and a.arm!=\"R\" else None)"),
    ("    assert before==after and fn.decisions==[(a.arm==\"C\",True)]*2", "    assert before==after and fn.decisions==[(a.arm!=\"R\",True)]*2"),
    ("    def byte(self,history,t,value,dtype):", "    def byte(self,history,t,value,dtype,local=None):"),
    ("        c.write(history,t,value,dtype)", "        assert self.arm==\"E2\" and local is not None\n        c.write(history,t,value,dtype,local)"),
]
def correctness():
    return e.adapted(original_correctness,e.CORRECTNESS,CORRECT_EDITS)
def bench():
    return e.adapted(original_bench,e.BENCH,BENCH_EDITS)
