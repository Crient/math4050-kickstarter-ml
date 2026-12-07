"""Gechleng Lim: save only new final-review display outputs; no model fitting."""
# Same protected review runner as validation, selecting the final-review tag only.
from pathlib import Path
source=Path(__file__).with_name('run_math4050_review_Gechleng_Lim.py').read_text()
source=source.replace('math4050-validation-review','math4050-final-review')
exec(compile(source,str(Path(__file__)), 'exec'))
