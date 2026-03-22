"""
Reports and error mining module.

Provides:
- Error mining: Export FP/FN/uncertain samples for analysis
- Visual galleries: HTML galleries for error review
- Experiment export: Comprehensive artifact saving
"""

from .error_mining import export_errors, ErrorMiner
from .galleries import generate_html_gallery, generate_markdown_report
from .export import save_run_artifacts, export_experiment_summary

__all__ = [
    "export_errors",
    "ErrorMiner",
    "generate_html_gallery",
    "generate_markdown_report",
    "save_run_artifacts",
    "export_experiment_summary",
]
