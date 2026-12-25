"""Publication-ready tables (CSV, Markdown, LaTeX booktabs) and 300 DPI plots."""

from floodvqa.reporting.plots import generate_all_plots, plot_pareto_comparison
from floodvqa.reporting.tables import export_master_comparison, export_run_tables

__all__ = [
    "export_master_comparison",
    "export_run_tables",
    "generate_all_plots",
    "plot_pareto_comparison",
]
