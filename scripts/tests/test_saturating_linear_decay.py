"""D09 independent signed-leak regression, including BPTT boundary derivatives."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research"))

from utils.neuron_models import _saturating_linear_leak, feedforward_layer, recurrent_layer
import rsnn_dynamics_probe as baseline

DEVICES=["cpu",pytest.param("cuda:0",marks=pytest.mark.skipif(
    not torch.cuda.is_available(),reason="CUDA unavailable"))]
DTYPES=[torch.float32,torch.float64]

@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("delta",[0.,.25])
def test_signed_leak_values_and_derivatives(device,dtype,delta):
    # Test exact boundaries and adjacent representable values, not finite
    # differences at nondifferentiable points.
    centers=torch.tensor([-delta,0.,delta],dtype=dtype)
    values=torch.cat((torch.tensor([-1.,-.125,0.,.125,1.],dtype=dtype),
        centers,torch.nextafter(centers,torch.full_like(centers,-float("inf"))),
        torch.nextafter(centers,torch.full_like(centers,float("inf")))))
    # Subnormal behavior can be backend dependent; avoid subnormal inputs
    # in the zero-decrement case while retaining exact zero and normal neighbors.
    values=values[(values==0)|(values.abs()>=torch.finfo(dtype).tiny)]
    x=values.to(device).requires_grad_()
    y=_saturating_linear_leak(x,delta)
    expected=[]; derivatives=[]
    for v in values.tolist():
        if v>delta: expected.append(v-delta); derivatives.append(1.)
        elif v<-delta: expected.append(v+delta); derivatives.append(1.)
        else: expected.append(0.); derivatives.append(0.)
    torch.testing.assert_close(y,torch.tensor(expected,dtype=dtype,device=device),rtol=0,atol=0)
    y.sum().backward()
    torch.testing.assert_close(x.grad,torch.tensor(derivatives,dtype=dtype,device=device),rtol=0,atol=0)

@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",DTYPES)
def test_independent_state_and_tangent_oracle(device,dtype,monkeypatch):
    # Reuse the frozen P2c scalar/tangent oracle and exact original fixtures.
    # Its legacy comparison is intentionally NOT the acceptance target.
    monkeypatch.setattr(baseline,"DT",dtype)
    rows=baseline.tiny(torch.device(device))
    assert len(rows)==32
    rtol,atol=(3e-5,2e-6) if dtype==torch.float32 else (1e-10,1e-12)
    for row in rows:
        obs=row["observed"]; ref=row["saturating_oracle"]
        assert row["repeat_exact"],row["name"]
        for key in ("v","z","s","mask","drive_grad","rec_grad"):
            if key not in obs: continue
            if key in ("z","mask"):
                np.testing.assert_array_equal(obs[key],ref[key],err_msg=row["name"])
            else:
                np.testing.assert_allclose(obs[key],ref[key],rtol=rtol,atol=atol,err_msg=row["name"]+"/"+key)
        if "final_counter" in obs:
            expected=np.zeros((3,2)); expected[:2]=np.asarray(ref["counter"])[:,-1]
            np.testing.assert_array_equal(obs["final_counter"],expected)

@pytest.mark.parametrize("kind",[feedforward_layer,recurrent_layer])
@pytest.mark.parametrize("delta",[-.25,float("nan"),float("inf"),-float("inf")])
def test_invalid_linear_decrement(kind,delta):
    kw=dict(nb_inputs=1,nb_neurons=1,batch_size=1,fwd_weight_scale=1.,
            alpha=0.,beta=delta,linear_decay=True,device=torch.device("cpu"))
    if kind is recurrent_layer: kw["rec_weight_scale"]=1.
    with pytest.raises(ValueError,match="finite and nonnegative"):
        kind(**kw)
