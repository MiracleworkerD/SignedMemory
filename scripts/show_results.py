"""Display the supplied primary result summaries without fitting models."""
from pathlib import Path
import json
ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ['general7b', 'math1p5b', 'prefix_prm_math', 'gsm_general7b', 'gsm_math1p5b', 'prefix_prm_gsm']
print('Within-position signed balanced SNR (training-supported positions)')
print(f'{"Setting":<20} {"Current":>9} {"Colored":>9} {"Finite":>9} {"Tuned":>9}')
for name in SETTINGS:
    d = json.loads((ROOT / f'results/snr/evaluation_{name}.json').read_text())
    methods = ['per_step', 'colored_kernel_balanced', 'finite_colored_fisher', 'ewma_tuned_position_snr']
    values = [d['summary'][m]['position_snr']['estimate'] for m in methods]
    print(f'{name:<20}' + ''.join(f'{v:10.3f}' for v in values))
