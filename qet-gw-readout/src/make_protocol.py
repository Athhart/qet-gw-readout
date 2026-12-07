"""Build the two opening vector figures from editable TikZ and saved data.

All manuscript figures are precompiled: this script is needed only when editing
figures, not to compile paper.tex. The diagram's positions are schematic; its
control times, flat-reference null arrivals and wave support are the parameters stated in the
manuscript. The second figure uses the independently evaluated waveform data.
"""
from __future__ import annotations
from pathlib import Path
import shutil
import subprocess
import numpy as np
import fitz
from qetgw import bump

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'figure_sources'
FIG = ROOT / 'figures'

PREAMBLE = r'''\documentclass[tikz,border=4pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern,amsmath,amssymb}
\usetikzlibrary{arrows.meta,calc,decorations.pathreplacing}
\definecolor{ink}{HTML}{1E3348}
\definecolor{muted}{HTML}{596977}
\definecolor{alice}{HTML}{087F8C}
\definecolor{bob}{HTML}{B96722}
\definecolor{wave}{HTML}{6953A5}
\definecolor{lightwave}{HTML}{F0ECF7}
\definecolor{lightalice}{HTML}{EBF7F6}
\definecolor{lightbob}{HTML}{FCF2E8}
\definecolor{rule}{HTML}{CAD3DA}
\definecolor{zero}{HTML}{5D7488}
\begin{document}
\begin{tikzpicture}[x=1cm,y=1cm,>=Latex,
  every node/.style={font=\sffamily\fontsize{9}{11}\selectfont,text=ink},
  panel/.style={font=\sffamily\bfseries\fontsize{11}{13}\selectfont,anchor=west},
  small/.style={font=\sffamily\fontsize{8}{10}\selectfont},
  tinylabel/.style={font=\sffamily\fontsize{7.5}{9}\selectfont},
  axis/.style={draw=muted,line width=.55pt,-{Latex[length=2mm]}},
  keyline/.style={line width=1.35pt,line join=round,line cap=round}]
'''
END = '\\end{tikzpicture}\n\\end{document}\n'


def path(points: np.ndarray) -> str:
    return ' '.join(('(%0.6f,%0.6f)' % tuple(p)) for p in points)


def build_protocol() -> None:
    def x(t: float) -> float:
        return 2.1 + 1.64 * (t + 1)
    xa0, xa1, xw0, xw1, xb0, xb1 = [x(t) for t in (-1,1,2,4,5,7)]
    y_a, y_b = 5.70, 8.25
    lines=[PREAMBLE]
    lines += [r'\useasboundingbox (0,0) rectangle (16.15,10.25);',
              r'\node[panel] at (0.10,9.90) {(a) A vacuum correlation across an intervening wave};']
    # Highlight the spacetime strip traversed by the gravitational wave.
    lines.append(fr'\fill[lightwave,rounded corners=3pt] ({xw0:.4f},4.90) rectangle ({xw1:.4f},9.43);')
    lines.append(fr'\node[align=center,text=wave,font=\sffamily\bfseries\fontsize{{9}}{{11}}\selectfont] at ({x(3):.4f},9.02) {{gravitational wave\\$2<u/T<4$}};')
    lines.append(fr'\node[tinylabel,text=wave] at ({x(3):.4f},8.57) {{propagation along $+z$ (not shown)}};')
    # Timelike worldlines in the transverse space-time section.
    for y, who, position in [(y_a,'Alice','$x_\\perp=0$'), (y_b,'Bob','$x_\\perp=D$')]:
        lines.append(fr'\draw[rule,line width=.9pt] (1.83,{y}) -- (15.65,{y});')
        lines.append(fr'\node[anchor=east,align=right] at (1.64,{y}) {{\textbf{{{who}}}\\{position}}};')
    # Direct scalar fronts; the last front also bounds latest-record arrival.
    for t0, lw, dash in [(-1,.7,'densely dotted'),(1,1.1,'dashed')]:
        lines.append(fr'\draw[muted,line width={lw}pt,{dash},->] ({x(t0):.4f},{y_a}) -- ({x(t0+3):.4f},{y_b});')
    lines.append(fr'\node[small,rotate=27,fill=white,inner sep=2pt] at ({x(2.5):.4f},7.075) {{reference front / record}};')
    lines.append(fr'\node[tinylabel,rotate=27,text=muted] at ({x(.19):.4f},6.49) {{first reference front}};')
    # Actual controls, short captions, and local flat intervals.
    lines.append(fr'\draw[alice,line width=6pt,line cap=round] ({xa0:.4f},{y_a}) -- ({xa1:.4f},{y_a});')
    lines.append(fr'\node[anchor=north,align=center,text=alice] at ({x(0):.4f},5.50) {{\textbf{{local measurement}}\\record $a_n=\pm1$}};')
    lines.append(fr'\draw[bob,line width=6pt,line cap=round] ({xb0:.4f},{y_b}) -- ({xb1:.4f},{y_b});')
    lines.append(fr'\node[anchor=south,align=center,text=bob] at ({x(6):.4f},8.49) {{\textbf{{conditional feedback}}\\net work $W_B$}};')
    lines.append(fr'\fill[ink] ({x(4):.4f},{y_b}) circle (1.5pt);')
    lines.append(fr'\node[small,anchor=north] at ({x(4.5):.4f},8.04) {{record available}};')
    lines.append(fr'\draw[<->,ink,line width=.7pt] ({x(4)+.08:.4f},7.62) -- ({x(5)-.08:.4f},7.62);')
    lines.append(fr'\node[tinylabel,align=center] at ({x(4.5):.4f},7.27) {{wait beyond\\the last front}};')
    lines.append(fr'\node[small,text=muted] at ({x(6):.4f},6.33) {{direct scalar disturbance has passed}};')
    # Shared guide lines into the pulse panel.
    lines.append(r'\node[panel] at (0.10,4.35) {(b) Both operations take place in flat regions};')
    for t in [-1,1,2,4,5,7]:
        lines.append(fr'\draw[rule,densely dotted,line width=.5pt] ({x(t):.4f},1.00) -- ({x(t):.4f},3.90);')
    lines.append(fr'\fill[lightwave] ({xw0:.4f},1.01) rectangle ({xw1:.4f},3.88);')
    lines.append(fr'\draw[axis] (1.82,1.00) -- (15.68,1.00);')
    lines.append(fr'\draw[axis] (1.87,1.00) -- (1.87,3.68);')
    lines.append(r'\node[small,rotate=90] at (.82,2.31) {profile / peak value};')
    lines.append(r'\node[small,anchor=north] at (8.59,.23) {proper time $t/T$ along the probes ($z_0=0$)};')
    for t in [-1,0,1,2,3,4,5,6,7]:
        lines.append(fr'\draw[muted] ({x(t):.4f},.96)--({x(t):.4f},1.04);\node[tinylabel,anchor=north] at ({x(t):.4f},.89) {{{t}}};')
    for v in [0,1]:
        lines.append(fr'\node[tinylabel,anchor=east] at (1.72,{1+2.15*v}) {{{v}}};')
    a=np.genfromtxt(ROOT/'data/intervening_wave_profiles.csv',delimiter=',',names=True)
    use=np.linspace(0,len(a)-1,450).astype(int)
    for key,color,style,label,ctr in [('qA','alice','solid',r'$q_A(t)$',0),('g_wave','wave','dashed',r'$g_+(t)$',3),('qB','bob','solid',r'$q_B(t)$',6)]:
        amp=a[key]/max(abs(a[key]));p=np.column_stack([2.1+1.64*(a['t_T'][use]+1),1+2.15*amp[use]])
        lines.append(fr'\draw[{color},keyline,{style}] plot coordinates {{{path(p)}}};')
        lines.append(fr'\node[text={color},font=\sffamily\bfseries\fontsize{{10}}{{12}}\selectfont] at ({x(ctr):.4f},3.49) {{{label}}};')



    lines.append(END)
    (SRC/'fig01_protocol.tex').write_text('\n'.join(lines))


def build_readout() -> None:
    a=np.genfromtxt(ROOT/'data/burst_shapes.csv',delimiter=',',names=True)
    b=np.genfromtxt(ROOT/'data/burst_profile_comparison.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    lines=[PREAMBLE,r'\useasboundingbox (0,0) rectangle (16.10,6.20);',
           r'\node[panel] at (.08,5.94) {(a) Equal-area and zero-area waveforms};',
           r'\node[panel] at (8.57,5.94) {(b) Energetic readout};']
    x=lambda u:1.15+(u-1.7)*2.58
    y=lambda v:2.25+1.12*v
    lines.append(r'\fill[lightwave] (1.924,1.08) rectangle (7.084,4.78);')
    lines.append(r'\draw[axis] (.99,2.25)--(8.04,2.25);\draw[axis] (1.00,.88)--(1.00,4.94);')
    for u in [2,2.5,3,3.5,4]:
        lines.append(fr'\draw[muted] ({x(u):.4f},2.21)--({x(u):.4f},2.29);\node[tinylabel,anchor=north] at ({x(u):.4f},.86) {{{u:g}}};')
    for v in [-1,0,1,2]:
        lines.append(fr'\node[tinylabel,anchor=east] at (.85,{y(v):.4f}) {{{v}}};')
    lines.append(r'\node[small,rotate=90] at (.17,2.86) {$g_+(u)$};\node[small] at (4.40,.39) {retarded time $u/T$};')
    for key,color,style in [('wide','wave','solid'),('narrow_equal_area','alice','dashed'),('zero_area','zero','dashdotted')]:
        sel=np.arange(0,len(a),2);p=np.column_stack([x(a['u_T'][sel]),y(a[key][sel])])
        lines.append(fr'\draw[{color},keyline,{style}] plot coordinates {{{path(p)}}};')
    # Compact, line-style legend directly above the axes.
    for yy,color,style,lab in [(5.40,'wave','solid','broad, positive area'),(5.06,'alice','dashed','narrow, equal area'),(4.72,'zero','dashdotted','bipolar, zero area')]:
        lines.append(fr'\draw[{color},keyline,{style}] (1.2,{yy})--(1.86,{yy});\node[small,anchor=west] at (2.03,{yy}) {{{lab}}};')
    lines.append(r'\draw[axis] (9.16,1.21)--(15.76,1.21);\draw[axis] (9.16,1.21)--(9.16,4.97);')
    lines.append(r'\node[small,rotate=90] at (8.54,3.10) {$W_{B,1}/W_{B,1}^{\mathrm{broad}}$};')
    for v in [0,.5,1]:
        yy=1.21+3*v
        lines.append(fr'\draw[rule,densely dotted] (9.16,{yy})--(15.5,{yy});\node[tinylabel,anchor=east] at (9.03,{yy}) {{{v:g}}};')
    for i,(row,color,lab) in enumerate(zip(b,['wave','alice','zero'],['broad','narrow','bipolar'])):
        xx=10.40+2*i;val=float(row['W1']/b[0]['W1'])
        if abs(val)>1e-12:
            lines.append(fr'\fill[{color}!17] ({xx-.43:.4f},1.21) rectangle ({xx+.43:.4f},{1.21+3*val:.4f});')
            lines.append(fr'\draw[{color},line width=1.25pt] ({xx-.43:.4f},1.21)--({xx-.43:.4f},{1.21+3*val:.4f})--({xx+.43:.4f},{1.21+3*val:.4f})--({xx+.43:.4f},1.21);')
        else:
            lines.append(fr'\draw[{color},line width=1.8pt] ({xx-.28:.4f},1.21)--({xx+.28:.4f},1.21);')
        lines.append(fr'\node[text={color},font=\sffamily\bfseries\fontsize{{11}}{{13}}\selectfont] at ({xx},{1.47+3*val:.4f}) {{{val:g}}};')
        lines.append(fr'\node[small,align=center,anchor=north] at ({xx},1.04) {{{lab}\\$\mathcal H/T={float(row["area"]):.3f}$}};')
    lines.append(r'\node[small,align=center] at (12.49,5.35) {same controls and source costs\\$W_B=W_{B,0}+h_0W_{B,1}+O(h_0^2)$};')
    lines.append(END)
    (SRC/'fig_intervening_readout.tex').write_text('\n'.join(lines))


def compile_figure(name: str) -> None:
    compiler=shutil.which('pdflatex')
    if compiler is None:
        raise RuntimeError('pdflatex is required only to rebuild the editable vector figures.')
    result=subprocess.run([compiler,'-interaction=nonstopmode','-halt-on-error',name+'.tex'],cwd=SRC,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    if result.returncode:
        raise RuntimeError(result.stdout[-5000:])
    shutil.copy2(SRC/(name+'.pdf'),FIG/(name+'.pdf'))
    doc=fitz.open(FIG/(name+'.pdf'))
    if len(doc)!=1:
        raise RuntimeError(f'{name}: expected one figure page')
    doc[0].get_pixmap(matrix=fitz.Matrix(2.8,2.8),alpha=False).save(FIG/(name+'.png'))
    doc.close()
    # Optional secondary editable/portable vector format; PDF is the master.
    svg=shutil.which('pdftocairo')
    if svg:
        subprocess.run([svg,'-svg',str(FIG/(name+'.pdf')),str(FIG/(name+'.svg'))],check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    for suffix in ['.aux','.log','.pdf']:
        (SRC/(name+suffix)).unlink(missing_ok=True)


def main() -> None:
    SRC.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
    u=np.linspace(1.7,4.3,800)
    wide=bump(u-3)[0]
    narrow=2*bump(2*(u-3))[0]
    zero=bump(2*(u-2.5))[0]-bump(2*(u-3.5))[0]
    np.savetxt(ROOT/'data/burst_shapes.csv', np.column_stack([u,wide,narrow,zero]),
               delimiter=',', header='u_T,wide,narrow_equal_area,zero_area', comments='')
    build_protocol();build_readout()
    for name in ['fig01_protocol','fig_intervening_readout']:
        compile_figure(name)
    print('Rebuilt two opening figures as vector PDF, PNG, SVG, and editable TikZ source.')

if __name__=='__main__':
    main()
