"""Optional MX accelerator. Reference path when MX_CPU_LIB is unset."""
import ctypes, os
import torch
from tri_quant import modules as tq
from functools import partial
import numpy as np

def enable():
    if 'MX_CPU_LIB' not in os.environ:
        return
    fn=ctypes.CDLL(os.environ['MX_CPU_LIB']).round32
    fn.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t]
    original=tq.quantize
    def mx(w,fmt='mxfp4',*,diagnostics=False):
        if (fmt!='mxfp4' or w.device.type!='cpu' or w.dtype!=torch.float32 or
                w.shape[-1]%32 or not w.numel()):
            return original(w,fmt,diagnostics=diagnostics)
        a=w.contiguous()
        y=torch.empty_like(a)
        if fn(a.data_ptr(),y.data_ptr(),a.numel()) or not torch.isfinite(y.abs().max()):
            return original(w,fmt,diagnostics=diagnostics)
        return (y,0.) if diagnostics else y
    x=torch.randn(20000,32,generator=torch.Generator().manual_seed(120))
    x[:9,0]=torch.tensor([0,.25,.75,1.25,1.75,2.5,3.5,5,6])
    x[:9,1]=6.
    for j in range(-8,9):
        a=x*(2.**(j/8))
        assert torch.equal(mx(a),original(a))
    tq.quantize=mx
    print('CPU MX parity: 17 x 20000 groups',flush=True)
