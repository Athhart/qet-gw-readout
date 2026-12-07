"""Write the manuscript's numerical table from computed JSON, without copied values."""
from pathlib import Path
import json,math
ROOT=Path(__file__).resolve().parents[1]

def main():
    v=json.loads((ROOT/'results/numerical_summary.json').read_text())['burst_Omega0']
    s=r'''\begin{table}[htbp]
\caption{One finite-duration energetic readout. A plus burst $g_+(u)=b(u/T-3)$ lies wholly between nonoscillating controls, with $D/T=3$, $\tau/T=6$, $F_+=1$, and $E_AT=0.1$. Corrections in the table are coefficients of $h_0$, not finite-strain changes.}
\label{tab:example}
\begin{ruledtabular}
\begin{tabular}{lc}
Quantity & Value\\
'''
    for name,key in [(r'$V_0T^4$','V'),(r'$\Xi_0T^3$','Xi'),(r'$K_0T^5$','K'),(r'$C_0T^4$','C0'),(r'$C_1T^4$','C1'),(r'$W_{B,0}T$','W0'),(r'$W_{B,1}T$','W1'),(r'$\eta_0$','eta0'),(r'$\mathcal R_W$','R')]:
        a=v[key]
        if abs(a)<.001:
            e=int(math.floor(math.log10(abs(a))));val=rf'${a/10**e:.6f}\times10^{{{e}}}$'
        else:val=f'${a:.7f}$'
        s+=name+' & '+val+r'\\'+'\n'
    s+=r'\end{tabular}\end{ruledtabular}\end{table}'+'\n'
    (ROOT/'manuscript/numerical_example.tex').write_text(s)
if __name__=='__main__':main()
