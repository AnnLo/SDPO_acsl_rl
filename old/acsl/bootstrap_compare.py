import json,numpy as np,pandas as pd
D='/leonardo_work/AIFAC_F02_1251/anna/SDPO_acsl_rl/output_logs/eval/'
base={'8b':'Qwen3-8B','4b':'Qwen3-4B','3b':'Qwen2.5-Coder-3B-Instruct'}
def load(p):
    df=pd.DataFrame(json.load(open(D+p))['samples'])
    df['pass_rate']=(df.reward_no_verify-0.1*df.compiles)/0.9
    return df.groupby('problem')[['all_tests','pass_rate','compiles','reward_no_verify']].mean()
rng=np.random.default_rng(0); B=10000
M=['all_tests','pass_rate','reward_no_verify']
def cmp(a,b,la,lb):
    a,b=a.align(b,join='inner',axis=0); n=len(a)
    idx=rng.integers(0,n,(B,n))
    out=[]
    for m in M:
        d=(b[m]-a[m]).values; bs=d[idx].mean(1)
        lo,hi=np.percentile(bs,[2.5,97.5]); p=2*min((bs<=0).mean(),(bs>=0).mean())
        star='*' if lo>0 or hi<0 else ' '
        out.append(f"{m[:9]:>9} {d.mean()*100:+5.1f} [{lo*100:+5.1f},{hi*100:+5.1f}]{star}")
    print(f"{lb+' vs '+la:38s} n={n:2d} | "+' | '.join(out))
for ds in ['acsl_code','mceval_c']:
    print(f"\n===== {ds}   (diff in points, 95% paired bootstrap CI over problems; * = excludes 0)")
    for sz in ['8b','4b','3b']:
        b=load(f"base_{base[sz]}_{ds}_n16.json"); R={}
        for meth in ['sdpo_gen','sdpo_gen_fb','grpo_onpolicy']:
            try: R[meth]=load(f"{meth}_{sz}_v2_step40_{ds}.json")
            except FileNotFoundError: continue
            cmp(b,R[meth],'base',f"{meth}_{sz}")
        if 'sdpo_gen_fb' in R:
            for o in ['sdpo_gen','grpo_onpolicy']:
                if o in R: cmp(R[o],R['sdpo_gen_fb'],o,f"fb_{sz}")
