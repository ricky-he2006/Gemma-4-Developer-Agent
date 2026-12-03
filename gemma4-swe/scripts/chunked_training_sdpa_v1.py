"""Exact query-chunked SDPA with checkpointed blocks for training memory."""
import torch
from torch.utils.checkpoint import checkpoint

def install(chunk_size=256):
    original = torch.nn.functional.scaled_dot_product_attention
    def chunked(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
        if query.shape[-2] <= chunk_size or dropout_p != 0:
            return original(query,key,value,attn_mask=attn_mask,dropout_p=dropout_p,is_causal=is_causal,**kwargs)
        outputs=[]
        def attend(q,k,v,mask):
            return original(q,k,v,attn_mask=mask,dropout_p=0.0,is_causal=False,**kwargs)
        for start in range(0,query.shape[-2],chunk_size):
            end=min(start+chunk_size,query.shape[-2])
            mask=attn_mask
            if mask is not None and mask.shape[-2] != 1:
                mask=mask[...,start:end,:]
            if is_causal:
                causal=torch.arange(key.shape[-2],device=query.device)[None,:] <= torch.arange(start,end,device=query.device)[:,None]
                if mask is None:mask=causal
                elif mask.dtype==torch.bool:mask=mask & causal
                else:mask=mask.masked_fill(~causal,float('-inf'))
            q=query[...,start:end,:]
            if torch.is_grad_enabled() and any(x.requires_grad for x in (q,key,value)):
                output=checkpoint(attend,q,key,value,mask,use_reentrant=False)
            else:output=attend(q,key,value,mask)
            outputs.append(output)
        return torch.cat(outputs,dim=-2)
    torch.nn.functional.scaled_dot_product_attention=chunked
    return original

if __name__=='__main__':
    torch.manual_seed(3)
    original=install(3)
    for causal in [False,True]:
        q=torch.randn(1,2,9,4,requires_grad=True);k=torch.randn(1,2,9,4,requires_grad=True);v=torch.randn(1,2,9,4,requires_grad=True)
        expected=original(q,k,v,is_causal=causal)
        actual=torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=causal)
        assert torch.allclose(expected,actual,atol=1e-6)
        g1=torch.autograd.grad(expected.square().sum(),(q,k,v),retain_graph=True)
        g2=torch.autograd.grad(actual.square().sum(),(q,k,v))
        assert all(torch.allclose(a,b,atol=2e-6) for a,b in zip(g1,g2))
    print('PASS: chunked outputs and gradients match full attention')
