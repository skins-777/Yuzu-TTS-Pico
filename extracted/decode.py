# SPDX-License-Identifier: Apache-2.0
"""Decode column indices and nonzero values directly into CSR arrays."""
import numpy as np
import json,lzma,struct
N=256

def unpack(path):
    raw=memoryview(path.read_bytes())
    if raw[:4]!=b'YZS2':raise ValueError('Unsupported voice')
    m,n=struct.unpack_from('<II',raw,4)
    aux=lzma.decompress(raw[12:12+n])
    rank,table=json.loads(aux[:m])
    bits=np.frombuffer(raw[12+n:],'<u2')
    state=bits[:2*N].view('<u4').copy()
    p=m
    j=2*N
    def read(dtype,count):
        nonlocal p
        x=np.frombuffer(aux,dtype,count,p)
        p+=x.nbytes
        return x
    def scale(count):
        a,b=read('<f4',2)
        return np.exp2(a-b*read('u1',count).astype('f'))
    def stream(size,low,counts):
        nonlocal j
        freq=np.array(counts,dtype=np.uint32)
        start=np.cumsum(freq,dtype=np.uint32)-freq
        lut=np.repeat(np.arange(len(freq),dtype=np.int32),freq.astype(int))
        if len(lut)!=4096:raise ValueError('Invalid frequencies')
        y=np.empty(size,dtype='i')
        for i in range(0,size,N):
            s=state[:size-i]
            rem=s&4095
            sym=lut[rem]
            y[i:i+N]=sym+low
            s[:]=freq[sym]*(s>>12)+rem-start[sym]
            take=s<65536
            end=j+int(take.sum())
            s[take]=(s[take]<<16)|bits[j:end]
            j=end
        return y
    data={}
    for name,shape,kind,*info in table:
        n=int(np.prod(shape))
        if kind=='f':
            w=read('<f2',n).astype('f')
        elif kind=='b':
            w=read('i1',n).astype('f')*read('<f4',1)[0]
        else:
            r=shape[0]
            c=n//r
            a,b=scale(r),scale(c)
            parts=[stream(*group) for group in info[0]]
            if kind=='s':
                idx=np.concatenate(parts[::2]).cumsum(dtype='i')-1
                row,col=np.divmod(idx,c)
                data[name+'cols']=col
                data[name+'crow']=np.searchsorted(row,np.arange(r+1)).astype('i')
                data[name+'values']=np.concatenate(parts[1::2]).astype('f')*a[row]*b[col]
                if len(info)>1:
                    d=info[1]
                    u,v=read('<f4',2)
                    z=stream((r+c)*d,*rank).astype('f')-7
                    data[name+'up']=z[:r*d].reshape(d,r).T*u
                    data[name+'down']=z[r*d:].reshape(c,d).T*v
                continue
            w=np.concatenate(parts).astype('f').reshape(r,c)*a[:,None]*b
        data[name]=w.reshape(shape)
    if p!=len(aux) or j!=len(bits) or np.any(state!=65536):
        raise ValueError('Corrupt voice')
    return data
