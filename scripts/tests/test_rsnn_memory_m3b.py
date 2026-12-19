"""M3b: actual production predicate, dispatch, failure and native replay."""
import ast
from contextlib import ExitStack
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from scripts.research.rsnn_memory_m3b_static import BLOBS,blob,restore
from scripts.tests.test_corrected_eprop import DEVICES,DTYPES,MODES
from scripts.tests.test_rsnn_checkpoint import case
from scripts.tests.test_rsnn_memory_m1 import exercise,freeze,layer_state
from scripts.tests.test_rsnn_memory_m1b import ForwardObserver
from utils import rsnn_integrity as ri,snn,train_snn as training
from utils.rsnn_rng import rng_scope

K=1048576
CUDA=pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA unavailable")


def pinned(module,name):
    path="utils/"+Path(module.__file__).name
    export=os.environ.get("RSNN_M3B_BASELINE_"+Path(path).stem.upper())
    if export:
        source=Path(export).read_text(encoding="utf-8")
    else:
        source=Path(module.__file__).read_text(encoding="utf-8")
        if path=="utils/train_snn.py":
            from scripts.research.rsnn_memory_m4b_static import restore_train
            from scripts.research.rsnn_memory_m5c2_static import restore_if_candidate
            source=restore_train(restore_if_candidate(source))
        source=restore(path,source)
    assert blob(source)==BLOBS[path]
    node=next(n for n in ast.parse(source).body
              if isinstance(n,ast.FunctionDef) and n.name==name)
    ns=dict(vars(module))
    exec(compile(ast.Module(body=[node],type_ignores=[]),export or "<verified M1b>", "exec"),ns)
    return ns[name]


def result(fn,named,stage="network activity"):
    try:
        fn(named,stage)
    except Exception as e:
        return type(e).__name__,str(e)
    return ("accepted","")


def bad(*names):
    return "FloatingPointError","network activity: non-finite "+", ".join(names)


class PredicateObserver:
    """Observe actual torch.isfinite inputs only during the selected predicate.

    No tensor retention, no value transfer, no per-chunk synchronization.
    """
    def __init__(self):
        self.calls=[]
        self.active=False
        self.regions=[]
        self.base_offset=0
        self.base_pointer=0

    def install(self):
        original=ri._activity_finite_flag
        finite=torch.isfinite
        def observed(t):
            assert not self.active and not torch.is_grad_enabled()
            self.active=True
            self.regions=[]
            self.base_offset=t.storage_offset() if t.layout==torch.strided else 0
            self.base_pointer=t.untyped_storage().data_ptr() if t.layout==torch.strided else None
            try:
                return original(t)
            finally:
                self.calls.append(dict(device=str(t.device),dtype=str(t.dtype),
                                       n=t.numel(),regions=self.regions))
                self.active=False
        def check(t):
            if self.active:
                if t.layout==torch.strided:
                    assert t.untyped_storage().data_ptr()==self.base_pointer
                    offset=t.storage_offset()-self.base_offset
                else:
                    offset=0
                self.regions.append([offset,t.numel()])
            return finite(t)
        stack=ExitStack()
        stack.enter_context(patch.object(ri,"_activity_finite_flag",observed))
        stack.enter_context(patch.object(torch,"isfinite",check))
        return stack


def regions(n,k):
    return [[start,min(k,n-start)] for start in range(0,n,k)]


@CUDA
@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("pos",[0,K-1,K,2*K,2*K+16])
@pytest.mark.parametrize("value",[float("nan"),float("inf"),-float("inf")])
def test_actual_chunk_boundary(dtype,pos,value):
    assert ri._FINITE_CHUNK_ELEMENTS==K
    n=2*K+17
    x=torch.ones(n,device="cuda",dtype=dtype)
    x[pos]=value
    before=freeze(x)
    obs=PredicateObserver()
    with obs.install(),ri._bounded_activity_scope(enabled=True):
        assert result(ri.finite_tensors,[("x",x)])==result(pinned(ri,"finite_tensors"),[("x",x)])==bad("x")
    assert obs.calls==[dict(device="cuda:0",dtype=str(dtype),n=n,regions=regions(n,K))]
    assert freeze(x)==before and not ri._BOUNDED_ACTIVITY.get()


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("n",[0,1,K-1,K,K+1])
def test_clean_dispatch(device,dtype,n):
    x=torch.ones(n,device=device,dtype=dtype)
    obs=PredicateObserver()
    with obs.install(),ri._bounded_activity_scope(enabled=True):
        assert result(ri.finite_tensors,[("x",x)])==result(pinned(ri,"finite_tensors"),[("x",x)])==("accepted","")
    expected=regions(n,K) if device=="cuda:0" and n>K else [[0,n]]
    assert len(obs.calls)==1 and obs.calls[0]["regions"]==expected


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("route",["transpose","stride2","expanded","channels_last","half","bfloat",
                                 "complex","bool","int","scalar","subclass"])
def test_layout_and_dtype_fallback(device,route):
    if route=="transpose":
        x=torch.ones((K//2+2,2),device=device).t()
    elif route=="stride2":
        x=torch.ones(2*K+4,device=device)[::2]
    elif route=="expanded":
        x=torch.ones(1,device=device).expand(K+1)
    elif route=="channels_last":
        x=torch.ones((2,3,2,K//12+1),device=device).contiguous(memory_format=torch.channels_last)
    elif route=="scalar":
        x=torch.tensor(float("nan"),device=device)
    elif route=="subclass":
        class Sub(torch.Tensor):
            pass
        x=torch.ones(K+1,device=device).as_subclass(Sub)
    else:
        dtype={"half":torch.float16,"bfloat":torch.bfloat16,"complex":torch.complex64,
               "bool":torch.bool,"int":torch.int64}[route]
        x=torch.ones(K+1,device=device,dtype=dtype)
    obs=PredicateObserver()
    with obs.install(),ri._bounded_activity_scope(enabled=True):
        assert result(ri.finite_tensors,[("x",x)])==result(pinned(ri,"finite_tensors"),[("x",x)])
    assert len(obs.calls)==1 and obs.calls[0]["regions"]==[[0,x.numel()]]


@CUDA
@pytest.mark.parametrize("dtype",DTYPES)
def test_offset_and_complete_groups(dtype):
    base=torch.ones(K+5,device="cuda",dtype=dtype)
    base[0]=float("nan");base[-1]=float("inf")
    x=base[2:-2].requires_grad_()
    y=x.detach().clone()
    y[0]=float("nan");y[-1]=-float("inf")
    obs=PredicateObserver()
    named=[("ok",x),("first",y),("again",y)]
    with obs.install(),torch.enable_grad(),ri._bounded_activity_scope(enabled=True):
        assert result(ri.finite_tensors,named)==result(pinned(ri,"finite_tensors"),named)==bad("first","again")
        assert torch.is_grad_enabled()
    assert len(obs.calls)==3 and all(c["regions"]==regions(K+1,K) for c in obs.calls)
    assert x.grad is None and not ri._BOUNDED_ACTIVITY.get()


@CUDA
@pytest.mark.parametrize("route",["cpu_first","cuda_first","second_group","missing","clean"])
def test_mixed_groups(route):
    c=torch.ones(K+1)
    g=torch.ones(K+2,device="cuda")
    if route in ("cpu_first","second_group","missing"): c[0]=float("nan")
    if route in ("cpu_first","cuda_first","missing"): g[-1]=float("inf")
    if route=="cpu_first":
        named=[("c",c),("g",g),("c2",c)]; expected=bad("c","c2"); devices=["cpu"]*2
    elif route=="cuda_first":
        named=[("g",g),("c",c),("g2",g)]; expected=bad("g","g2"); devices=["cuda:0"]*2
    elif route=="second_group":
        named=[("g",g),("c",c),("g2",g)]; expected=bad("c"); devices=["cuda:0"]*2+["cpu"]
    elif route=="missing":
        named=[("g",g),("missing",None),("c",c)]
        expected=("TypeError","network activity: missing tensor missing"); devices=[]
    else:
        named=[("c",c),("g",g),("c2",c)]; expected=("accepted",""); devices=["cpu"]*2+["cuda:0"]
    obs=PredicateObserver()
    with obs.install(),ri._bounded_activity_scope(enabled=True):
        assert result(ri.finite_tensors,named)==result(pinned(ri,"finite_tensors"),named)==expected
    assert [v["device"] for v in obs.calls]==devices
    assert all(v["regions"]==(regions(v["n"],K) if v["device"]=="cuda:0" else [[0,v["n"]]]) for v in obs.calls)


def test_scope_and_stage_restoration():
    x=torch.ones(2)
    obs=PredicateObserver()
    assert not ri._BOUNDED_ACTIVITY.get()
    with obs.install(),ri._bounded_activity_scope(enabled=True):
        ri.finite_tensors([("x",x)],"forward")
        assert not obs.calls
        with ri._bounded_activity_scope(enabled=False):
            ri.finite_tensors([("x",x)],"network activity")
        assert not obs.calls and ri._BOUNDED_ACTIVITY.get()
        with pytest.raises(RuntimeError,match="sentinel"):
            with ri._bounded_activity_scope(enabled=True):
                raise RuntimeError("sentinel")
        assert ri._BOUNDED_ACTIVITY.get()
        ri.finite_tensors([("x",x)],"network activity")
    assert len(obs.calls)==1 and not ri._BOUNDED_ACTIVITY.get()
    ri.finite_tensors([("x",x)],"network activity")
    assert len(obs.calls)==1


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("route",["public","weight_only","input_only","debug","diagnostics",
                                  "extended","grad_enabled","bptt","ordinary"])
def test_forward_scope_dispatch(device,route):
    p,layers,x=case("bptt_exponential" if route=="bptt" else "bellec",torch.float32,8,device)
    p.update(return_extended_recs=route=="extended",debug=route=="debug")
    grad=route in ("grad_enabled","bptt")
    kw={}
    if route not in ("public","input_only","grad_enabled","bptt"): kw["_eprop_weight_sink"]=[]
    if route not in ("public","weight_only","grad_enabled","bptt"): kw["_eprop_input_sink"]=[]
    if route=="diagnostics": kw["forward_diagnostics"]={}
    obs=PredicateObserver()
    with obs.install(),patch.object(ri,"_FINITE_CHUNK_ELEMENTS",16),torch.set_grad_enabled(grad),rng_scope(noise=torch.Generator().manual_seed(7)):
        snn.run_snn(x,layers,p,**kw)
    assert bool(obs.calls)==(route=="ordinary")
    if route=="ordinary":
        assert any(len(c["regions"])>1 for c in obs.calls)==(device=="cuda:0")
    assert not ri._BOUNDED_ACTIVITY.get()


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("fault",["multiple","shape","dtype_and_nonfinite","dtype_only"])
def test_internal_activity_rejection(device,fault):
    def arm(baseline):
        p,layers,x=case("frenkel",torch.float32,8,device)
        p["return_extended_recs"]=False
        kw=dict(_eprop_weight_sink=[],_eprop_input_sink=[])
        actual=snn.check_activity
        def inject(out,recs,*a):
            if fault=="shape":
                out=out[:,:-1]
            elif fault in ("dtype_and_nonfinite","dtype_only"):
                out=out.to(torch.float64)
            if fault!="dtype_only":
                out[0,0,0]=float("nan")
                recs[0][0,-1,-1]=float("inf")
            actual(out,recs,*a)
        obs=PredicateObserver()
        g=torch.Generator().manual_seed(123)
        with obs.install(),patch.object(ri,"_FINITE_CHUNK_ELEMENTS",16),patch.object(snn,"check_activity",inject),torch.no_grad(),rng_scope(noise=g):
            fn=pinned(snn,"run_snn") if baseline else snn.run_snn
            with pytest.raises((ValueError,FloatingPointError)) as caught:
                fn(x,layers,p,**kw)
        assert not kw["_eprop_weight_sink"] and not kw["_eprop_input_sink"]
        assert not ri._BOUNDED_ACTIVITY.get()
        assert bool(obs.calls)==(not baseline and fault!="shape")
        if not baseline and fault!="shape" and device=="cuda:0":
            assert any(len(c["regions"])>1 for c in obs.calls)
        return freeze((type(caught.value).__name__,str(caught.value),layer_state(layers),g.get_state()))
    assert arm(True)==arm(False)


def replay_arm(device,dtype,mode,config,baseline,monkeypatch,fault=None,route="ordinary"):
    """Actual native builder/replay; test-only K16 forces bounded small fixtures.

    Real K is independently exercised by the large predicate tests and memory arms.
    """
    obs=PredicateObserver()
    network_scopes=[]; native_scopes=[]
    network=snn.check_activity
    native=training.check_activity
    def network_check(*a,**kw):
        network_scopes.append((ri._BOUNDED_ACTIVITY.get(),torch.is_grad_enabled()))
        return network(*a,**kw)
    def native_check(*a,**kw):
        native_scopes.append((ri._BOUNDED_ACTIVITY.get(),torch.is_grad_enabled()))
        return native(*a,**kw)
    def forward(inputs,layers,params,**kw):
        fn=pinned(snn,"run_snn") if baseline else snn.run_snn
        return fn(inputs,layers,params,**kw)
    def train(*a,**kw):
        return pinned(training,"train")(*a,**kw)
    with obs.install(),monkeypatch.context() as m,torch.enable_grad():
        m.setattr(ri,"_FINITE_CHUNK_ELEMENTS",16)
        m.setattr(snn,"check_activity",network_check)
        m.setattr(training,"check_activity",native_check)
        m.setattr(training,"run_snn",forward)
        if baseline:
            m.setattr(training,"train",train)
        value=exercise(device,dtype,mode,route,config,False,monkeypatch,fault=fault,
                       early_release=not baseline and route=="ordinary" and mode in MODES)
    enabled=not baseline and route=="ordinary" and mode in MODES
    # Native check is outside the forward's no-grad scope.
    assert len(native_scopes)==(2 if fault else 4)
    assert all(scope==enabled and grad for scope,grad in native_scopes)
    assert sum(scope for scope,grad in network_scopes)==(len(native_scopes) if enabled else 0)
    assert all(not grad for scope,grad in network_scopes if scope)
    assert bool(obs.calls)==enabled
    if enabled:
        assert any(len(c["regions"])>1 for c in obs.calls)==(device=="cuda:0")
    assert not ri._BOUNDED_ACTIVITY.get()
    return value


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("mode",MODES)
@pytest.mark.parametrize("config",[0,1])
def test_pinned_native_replay(device,dtype,mode,config,monkeypatch):
    assert replay_arm(device,dtype,mode,config,True,monkeypatch)==replay_arm(device,dtype,mode,config,False,monkeypatch)


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("mode",MODES)
def test_second_native_activity_rejection(device,mode,monkeypatch):
    assert replay_arm(device,torch.float32,mode,1,True,monkeypatch,"activity")==replay_arm(device,torch.float32,mode,1,False,monkeypatch,"activity")


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("route",["debug","extended"])
def test_excluded_native_replay(device,route,monkeypatch):
    assert replay_arm(device,torch.float32,"bellec",1,True,monkeypatch,route=route)==replay_arm(device,torch.float32,"bellec",1,False,monkeypatch,route=route)
