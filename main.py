"""
main.py
========
Command-line interface for the Urban Traffic Anomaly Detection pipeline.

Usage examples:
    # Process a video with default config
    python main.py process --input dashcam.mp4

    # Process with custom config and skip every other frame
    python main.py process --input dashcam.mp4 --config config/custom.yaml --skip 1

    # Launch the dashboard
    python main.py dashboard

    # Run unit tests
    python main.py test
"""

import subprocess
import sys

import click
from loguru import logger
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()


@click.group()
@click.version_option(version="1.0.0", prog_name="traffic-anomaly")
def cli():
    """🚦 Urban Traffic Anomaly Detection — dashcam analysis pipeline."""
    pass


# ── Process command ────────────────────────────────────────────────────────────

@cli.command()
@click.option(
    "--input", "-i",
    required=True,
    type=click.Path(exists=True),
    help="Path to input dashcam video file.",
)
@click.option(
    "--output", "-o",
    default=None,
    type=click.Path(),
    help="Path for annotated output video. Auto-named if omitted.",
)
@click.option(
    "--config", "-c",
    default=None,
    type=click.Path(exists=True),
    help="Path to YAML config file. Defaults to config/config.yaml.",
)
@click.option(
    "--skip", "-s",
    default=0,
    type=int,
    show_default=True,
    help="Skip every Nth frame (0 = process every frame). Use 1 for 2x speed.",
)
@click.option(
    "--verbose", "-v",
    is_flag=True,
    default=False,
    help="Enable debug-level logging.",
)
def process(input, output, config, skip, verbose):
    """Process a dashcam video through the full anomaly detection pipeline."""
    console.print(
        Panel.fit(
            "[bold cyan]Urban Traffic Anomaly Detection[/bold cyan]\n"
            f"[dim]Input:[/dim] {input}",
            border_style="cyan",
        )
    )

    try:
        from src.pipeline import run_pipeline

        summary = run_pipeline(
            input_video=input,
            config_path=config,
            output_video=output,
            skip_frames=skip,
            verbose=verbose,
        )

        # ── Print results table ────────────────────────────────────────────────
        table = Table(title="Pipeline Summary", border_style="green")
        table.add_column("Metric", style="cyan", no_wrap=True)
        table.add_column("Value", style="white")

        table.add_row("Frames Processed", str(summary["total_frames_processed"]))
        table.add_row("Processing Speed", f"{summary['fps_processed']} fps")
        table.add_row("Unique Tracks", str(summary["total_unique_tracks"]))
        table.add_row("Rule-Based Anomalies", str(summary["total_rule_anomalies"]))
        table.add_row("ML Anomalies (IF)", str(summary["total_ml_anomalies"]))
        table.add_row("Total Anomaly Events", str(summary["total_anomaly_events"]))
        table.add_row("Processing Time", f"{summary['processing_time_sec']}s")
        table.add_row("Output Video", summary["output_video"])
        table.add_row("Tracks CSV", summary["csv_tracks"])
        table.add_row("Anomalies CSV", summary["csv_anomalies"])

        console.print(table)
        console.print("[bold green]✅ Pipeline completed successfully.[/bold green]")

    except Exception as e:
        logger.exception("Pipeline failed")
        console.print(f"[bold red]❌ Pipeline failed: {e}[/bold red]")
        sys.exit(1)


# ── Dashboard command ──────────────────────────────────────────────────────────

@cli.command()
@click.option("--port", default=8501, show_default=True, help="Streamlit port.")
@click.option("--host", default="localhost", show_default=True, help="Bind host.")
def dashboard(port, host):
    """Launch the Streamlit analytics dashboard."""
    console.print(
        Panel.fit(
            f"[bold cyan]Launching dashboard...[/bold cyan]\n"
            f"[dim]URL:[/dim] http://{host}:{port}",
            border_style="cyan",
        )
    )
    subprocess.run(
        [
            sys.executable, "-m", "streamlit", "run",
            "src/visualization/dashboard.py",
            "--server.port", str(port),
            "--server.address", host,
            "--browser.gatherUsageStats", "false",
        ],
        check=True,
    )


# ── Test command ───────────────────────────────────────────────────────────────

@cli.command()
@click.option("--coverage", is_flag=True, help="Generate coverage report.")
def test(coverage):
    """Run unit tests."""
    cmd = [sys.executable, "-m", "pytest", "tests/", "-v"]
    if coverage:
        cmd.extend(["--cov=src", "--cov-report=html"])
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    cli()
