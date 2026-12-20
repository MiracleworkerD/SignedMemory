'Tabulate the paper\'s existing simultaneous SNR intervals (results/snr/contrasts.csv) that the main text did not list.'
import json,csv
from pathlib import Path
R=Path(__file__).resolve().parents[1]/'results/snr/contrasts.csv'
rows=list(csv.DictReader(open(R)))
NAMES={'general7b':'MATH Gen.\\ 7B','math1p5b':'MATH Math\\ 1.5B','prefix_prm_math':'MATH PRM\\ 7B','gsm_general7b':'GSM8K Gen.\\ 7B','gsm_math1p5b':'GSM8K Math\\ 1.5B','prefix_prm_gsm':'GSM8K PRM\\ 7B'}
def cell(r):
    lo,hi=json.loads(r['simultaneous_six_setting95']);d=float(r['difference'])
    sig=lo>0 or hi<0
    s=f"${d:+.3f}$ $[{lo:+.3f},{hi:+.3f}]$"
    return ('\\textbf{'+s+'}') if sig else s
lines=[]
for metric in ['position_snr','pooled_snr']:
    for key in NAMES:
        c={r['contrast']:r for r in rows if r['setting']==key and r['metric']==metric}
        lines.append(f"{'Within' if metric=='position_snr' else 'Pooled'} & {NAMES[key]} & "+' & '.join(cell(c[k]) for k in ['colored_minus_per_step','colored_minus_white','colored_minus_snr_tuned'])+' \\\\')
    if metric=='position_snr': lines.append('\\midrule')
Path(__file__).with_suffix('.tex').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
