"""
Visual galleries for error review.

Generates:
- HTML galleries with images and metadata
- Markdown reports for GitHub/GitLab
- Comparison grids for model variants

2026 features:
- Responsive HTML galleries
- Uncertainty visualization
- Side-by-side model comparisons
"""

import base64
from pathlib import Path
from typing import List, Dict, Optional, Union
from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass
class GalleryItem:
    """Single item for gallery display."""
    idx: int
    image: Image.Image
    prob: float
    label: int
    pred: int
    title: Optional[str] = None
    metadata: Optional[Dict] = None


def _image_to_base64(img: Image.Image, format: str = "JPEG") -> str:
    """Convert PIL Image to base64 string for embedding in HTML."""
    import io
    buffer = io.BytesIO()
    img.convert("RGB").save(buffer, format=format)
    img_str = base64.b64encode(buffer.getvalue()).decode()
    return f"data:image/jpeg;base64,{img_str}"


def _get_border_color(prob: float, label: int, pred: int) -> str:
    """Get border color based on prediction correctness."""
    if label == pred:
        return "#28a745"  # Green for correct
    elif pred == 1:
        return "#dc3545"  # Red for FP
    else:
        return "#fd7e14"  # Orange for FN


def generate_html_gallery(
    items: List,
    dataset,
    title: str,
    output_path: Union[str, Path],
    max_items: int = 100,
    include_prob_bar: bool = True,
) -> Path:
    """Generate HTML gallery for visual review.
    
    Args:
        items: List of (idx, prob) tuples or ErrorSample objects
        dataset: HF dataset to get images from
        title: Gallery title
        output_path: Output HTML file path
        max_items: Maximum number of items to include
        include_prob_bar: Whether to show probability bars
        
    Returns:
        Path to generated HTML file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Create image directory
    img_dir = output_path.parent / f"{output_path.stem}_images"
    img_dir.mkdir(exist_ok=True)
    
    html_parts = [
        "<!DOCTYPE html>",
        "<html>",
        "<head>",
        f"<title>{title}</title>",
        "<style>",
        "body { font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }",
        "h1 { color: #333; }",
        ".gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 15px; }",
        ".item { background: white; border-radius: 8px; overflow: hidden; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }",
        ".item-header { padding: 10px; background: #f8f9fa; border-bottom: 1px solid #e9ecef; }",
        ".item-image { width: 100%; height: 200px; object-fit: cover; }",
        ".item-meta { padding: 10px; font-size: 12px; color: #666; }",
        ".prob-bar { height: 4px; background: #e9ecef; margin-top: 5px; }",
        ".prob-fill { height: 100%; background: linear-gradient(90deg, #dc3545 0%, #ffc107 50%, #28a745 100%); }",
        ".correct { border: 3px solid #28a745; }",
        ".fp { border: 3px solid #dc3545; }",
        ".fn { border: 3px solid #fd7e14; }",
        ".badge { display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: bold; }",
        ".badge-correct { background: #d4edda; color: #155724; }",
        ".badge-fp { background: #f8d7da; color: #721c24; }",
        ".badge-fn { background: #fff3cd; color: #856404; }",
        ".stats { background: white; padding: 15px; border-radius: 8px; margin-bottom: 20px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }",
        "</style>",
        "</head>",
        "<body>",
    ]
    
    # Title and stats
    html_parts.append(f"<h1>{title}</h1>")
    html_parts.append(f"<div class='stats'>Total samples: {len(items)} | Showing: {min(len(items), max_items)}</div>")
    
    # Gallery
    html_parts.append("<div class='gallery'>")
    
    for i, item in enumerate(items[:max_items]):
        # Extract info from item
        if hasattr(item, 'idx'):
            # ErrorSample object
            idx = item.idx
            prob = item.prob
            label = item.label
            pred = item.pred
            source = getattr(item, 'source', 'unknown')
            domain = getattr(item, 'domain', 'unknown')
        else:
            # (idx, prob) tuple
            idx, prob = item
            label = dataset[idx].get("label", -1)
            pred = int(prob > 0.5)  # Assume 0.5 threshold
            source = dataset[idx].get("source", "unknown")
            domain = dataset[idx].get("domain_type", "unknown")
        
        # Get image
        try:
            sample = dataset[idx]
            img = sample["image"]
            if not isinstance(img, Image.Image):
                img = Image.fromarray(img)
            
            # Save image
            img_name = f"sample_{idx:05d}.jpg"
            img_path = img_dir / img_name
            img.convert("RGB").save(img_path)
            
            # Determine styling
            correct = (label == pred)
            css_class = "correct" if correct else ("fp" if pred == 1 else "fn")
            badge_class = "badge-correct" if correct else ("badge-fp" if pred == 1 else "badge-fn")
            badge_text = "Correct" if correct else ("False Pos" if pred == 1 else "False Neg")
            
            # Probability bar width
            prob_pct = prob * 100
            
            html_parts.append(f"""
            <div class='item {css_class}'>
                <div class='item-header'>
                    <span class='badge {badge_class}'>{badge_text}</span>
                    <span style='float:right'>idx={idx}</span>
                </div>
                <img class='item-image' src='{img_dir.name}/{img_name}'>
                <div class='item-meta'>
                    prob={prob:.3f} | label={label} | pred={pred}<br>
                    src={source} | domain={domain}
                    {f"<div class='prob-bar'><div class='prob-fill' style='width:{prob_pct}%' /></div>" if include_prob_bar else ""}
                </div>
            </div>
            """)
        
        except Exception as e:
            html_parts.append(f"<div class='item'>Error loading idx={idx}: {e}</div>")
    
    html_parts.append("</div>")  # Close gallery
    html_parts.append("</body></html>")
    
    # Write HTML
    output_path.write_text("\n".join(html_parts))
    
    return output_path


def generate_markdown_report(
    run_dir: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Generate markdown summary report.
    
    Args:
        run_dir: Run directory with metrics
        output_path: Output markdown file path
        
    Returns:
        Path to generated markdown file
    """
    run_dir = Path(run_dir)
    
    if output_path is None:
        output_path = run_dir / "summary_report.md"
    else:
        output_path = Path(output_path)
    
    # Load metrics
    sections = []
    
    # Header
    sections.append(f"# Training Report: {run_dir.name}\n")
    
    # Config
    config_path = run_dir / "config_resolved.json"
    if config_path.exists():
        import json
        with open(config_path) as f:
            config = json.load(f)
        
        sections.append("## Configuration\n")
        sections.append(f"- **Model**: {config.get('model_name', 'N/A')}")
        sections.append(f"- **Backbone**: {config.get('backbone_type', 'N/A')}")
        sections.append(f"- **Adapter**: {config.get('adapter_method', 'N/A')}")
        sections.append(f"- **Loss**: {config.get('loss_type', 'N/A')}")
        sections.append(f"- **Epochs (PEFT)**: {config.get('epochs_peft', 'N/A')}")
        sections.append("")
    
    # Test metrics
    test_metrics_path = run_dir / "test_metrics.json"
    if test_metrics_path.exists():
        import json
        with open(test_metrics_path) as f:
            metrics = json.load(f)
        
        sections.append("## Test Set Performance\n")
        sections.append("| Metric | Value |")
        sections.append("|--------|-------|")
        
        key_metrics = [
            ("Accuracy", "eval_accuracy"),
            ("Balanced Accuracy", "eval_balanced_accuracy"),
            ("MCC", "eval_mcc"),
            ("F1", "eval_f1"),
            ("Precision", "eval_precision"),
            ("Recall", "eval_recall"),
            ("AUROC", "eval_auroc"),
        ]
        
        for name, key in key_metrics:
            val = metrics.get(key)
            if val is not None:
                sections.append(f"| {name} | {val:.4f} |")
        
        sections.append("")
    
    # Calibration
    cal_policy_path = run_dir / "calibration_policy.json"
    if cal_policy_path.exists():
        import json
        with open(cal_policy_path) as f:
            policy = json.load(f)
        
        sections.append("## Calibration\n")
        sections.append(f"**Policy**: {policy.get('policy', 'N/A')}\n")
    
    # Error summary
    error_summary_path = run_dir / "error_summary.json"
    if error_summary_path.exists():
        import json
        with open(error_summary_path) as f:
            errors = json.load(f)
        
        sections.append("## Error Analysis\n")
        sections.append(f"- **False Positives**: {errors.get('num_fp', 'N/A')}")
        sections.append(f"- **False Negatives**: {errors.get('num_fn', 'N/A')}")
        sections.append(f"- **Uncertain Predictions**: {errors.get('num_uncertain', 'N/A')}")
        sections.append("")
    
    # Write markdown
    output_path.write_text("\n".join(sections))
    
    return output_path


def generate_comparison_grid(
    run_dirs: List[Path],
    titles: List[str],
    output_path: Union[str, Path],
    metric_key: str = "eval_balanced_accuracy",
):
    """Generate comparison grid of multiple runs.
    
    Args:
        run_dirs: List of run directories
        titles: List of titles for each run
        output_path: Output HTML file path
        metric_key: Metric to compare
    """
    output_path = Path(output_path)
    
    rows = []
    for run_dir, title in zip(run_dirs, titles):
        metrics_path = run_dir / "test_metrics.json"
        
        if metrics_path.exists():
            import json
            with open(metrics_path) as f:
                metrics = json.load(f)
            
            val = metrics.get(metric_key, "N/A")
            val_str = f"{val:.4f}" if isinstance(val, float) else str(val)
            
            rows.append(f"""
            <tr>
                <td><strong>{title}</strong></td>
                <td>{val_str}</td>
                <td><a href="{run_dir}/summary_report.md">Details</a></td>
            </tr>
            """)
    
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Model Comparison</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 40px; }}
            table {{ border-collapse: collapse; width: 100%; max-width: 800px; }}
            th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
            th {{ background: #f8f9fa; font-weight: bold; }}
            tr:hover {{ background: #f5f5f5; }}
        </style>
    </head>
    <body>
        <h1>Model Comparison: {metric_key}</h1>
        <table>
            <tr><th>Model</th><th>{metric_key}</th><th>Link</th></tr>
            {''.join(rows)}
        </table>
    </body>
    </html>
    """
    
    output_path.write_text(html)
    
    return output_path
