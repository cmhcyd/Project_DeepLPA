from .config import validate_cwola_config
from .runner import train_cwola, infer_cwola

def compare_cwola_runs(run_specs, output_dir):
    from .diagnostics import compare_cwola_runs as compare
    return compare(run_specs, output_dir)


__all__ = ['validate_cwola_config', 'train_cwola', 'infer_cwola', 'compare_cwola_runs']
