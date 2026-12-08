"""Command-line interface for pycodegraph."""

import json
import pathlib

import click


@click.group()
@click.version_option()
def main() -> None:
    """pycodegraph - Static Python code analysis with LLM-generated summaries and diagram rendering."""
    pass


@main.command()
@click.option("--src", required=True, type=click.Path(exists=True), help="Source directory to analyze")
@click.option("--out", required=True, type=click.Path(), help="Output directory for JSON files")
@click.option("--verbose", is_flag=True, help="Enable verbose logging")
def analyze(src: str, out: str, verbose: bool) -> None:
    """Analyze Python code and generate structure.json and calls.json."""
    import logging

    from pycodegraph.analyzer.calls import analyze_calls
    from pycodegraph.analyzer.structure import analyze_structure

    if verbose:
        logging.basicConfig(level=logging.DEBUG)
        click.echo("Verbose mode enabled")
    else:
        logging.basicConfig(level=logging.WARNING)

    click.echo(f"Analyzing {src}...")

    # Create output directory
    out_path = pathlib.Path(out)
    out_path.mkdir(parents=True, exist_ok=True)

    # Analyze structure
    try:
        project = analyze_structure(src)

        # Write structure.json
        structure_file = out_path / "structure.json"
        structure_file.write_text(
            project.model_dump_json(indent=2, exclude_none=False) + "\n",
            encoding="utf-8",
        )
        click.echo(f"[OK] Structure analysis complete: {len(project.modules)} modules")
        click.echo(f"  Written to: {structure_file}")

        calls = analyze_calls(project)
        calls_file = out_path / "calls.json"
        calls_file.write_text(
            calls.model_dump_json(indent=2, exclude_none=False) + "\n",
            encoding="utf-8",
        )
        total_calls = sum(len(sequence.calls) for sequence in calls.root)
        click.echo(f"[OK] Call analysis complete: {len(calls.root)} functions, {total_calls} calls")
        click.echo(f"  Written to: {calls_file}")

    except Exception as e:
        click.secho(f"Error during analysis: {e}", fg="red", err=True)
        raise click.Abort() from e


@main.command()
@click.option("--input", "input_dir", required=True, type=click.Path(exists=True),
              help="Input directory containing JSON files")
@click.option("--provider", type=click.Choice(["lmstudio", "openai", "anthropic", "gemini", "ollama"]),
              default="lmstudio", help="LLM provider (default: lmstudio)")
@click.option("--model", help="Model name")
@click.option("--base-url", help="Base URL for LMStudio (default: http://localhost:1234)")
@click.option("--lang", default="cs", help="Summary language (default: cs)")
@click.option("--dry-run", is_flag=True, help="Show what would be processed without making API calls")
@click.option("--no-cache", is_flag=True, help="Disable cache")
@click.option("--refresh", is_flag=True, help="Refresh all cached entries")
@click.option("--verbose", is_flag=True, help="Enable verbose logging")
def annotate(input_dir: str, provider: str, model: str | None, base_url: str | None,
             lang: str, dry_run: bool, no_cache: bool, refresh: bool, verbose: bool) -> None:
    """Generate LLM summaries and create annotations.json."""
    import logging

    from pycodegraph.annotator.annotate import annotate_project
    from pycodegraph.annotator.providers.lmstudio import LMStudioProvider

    if verbose:
        logging.basicConfig(level=logging.DEBUG)
        click.echo("Verbose mode enabled")
    else:
        logging.basicConfig(level=logging.INFO)

    click.echo(f"Annotating code from {input_dir}...")

    # Determine model name
    if not model:
        if provider == "lmstudio":
            model = "local-model"
        else:
            click.secho("Error: --model is required for this provider", fg="red", err=True)
            raise click.Abort()

    click.echo(f"Provider: {provider}, Model: {model}, Language: {lang}")

    if dry_run:
        click.echo("[DRY RUN] No API calls will be made")

    # Initialize provider
    try:
        if provider == "lmstudio":
            llm_provider = LMStudioProvider(
                model=model,
                base_url=base_url,
            )
        else:
            click.secho(f"Error: Provider '{provider}' not yet implemented", fg="red", err=True)
            click.echo("Currently supported: lmstudio")
            raise click.Abort()

        # Run annotation
        input_path = pathlib.Path(input_dir)
        annotations = annotate_project(
            input_dir=input_path,
            provider=llm_provider,
            lang=lang,
            use_cache=not no_cache,
            refresh_cache=refresh,
            dry_run=dry_run,
        )

        # Write annotations.json
        if not dry_run:
            output_file = input_path / "annotations.json"
            output_file.write_text(
                annotations.model_dump_json(indent=2) + "\n",
                encoding="utf-8",
            )
            click.echo(f"[OK] Annotations complete: {len(annotations.entries)} entities")
            click.echo(f"  Written to: {output_file}")
        else:
            click.echo(f"[DRY RUN] Would annotate {len(annotations.entries)} entities")

    except Exception as e:
        click.secho(f"Error during annotation: {e}", fg="red", err=True)
        if verbose:
            import traceback
            traceback.print_exc()
        raise click.Abort() from e


@main.command()
@click.option("--input", "input_dir", required=True, type=click.Path(exists=True),
              help="Input directory containing JSON files")
@click.option("--format", type=click.Choice(["mermaid", "plantuml"]), default="mermaid",
              help="Output format (default: mermaid)")
@click.option("--diagram", type=click.Choice(["class", "sequence", "all"]), default="all",
              help="Diagram type to generate (default: all)")
@click.option("--entry", help="Entry point for sequence diagram (fully qualified name)")
@click.option("--depth", type=int, default=3, help="Maximum depth for sequence diagram (default: 3)")
@click.option("--output", type=click.Path(), help="Output file (default: stdout)")
@click.option("--verbose", is_flag=True, help="Enable verbose logging")
def render(input_dir: str, format: str, diagram: str, entry: str | None,
           depth: int, output: str | None, verbose: bool) -> None:
    """Render Mermaid or PlantUML diagrams from JSON files."""
    click.echo(f"Rendering {diagram} diagram(s) from {input_dir}...")
    if verbose:
        click.echo(f"Format: {format}, Entry: {entry}, Depth: {depth}")
    # TODO: Implement renderer
    if output:
        click.echo(f"Diagram written to {output}")
    else:
        click.echo("# Diagram would be output here")


@main.command()
@click.option(
    "--out",
    default="schema",
    show_default=True,
    type=click.Path(),
    help="Output directory for JSON Schema files",
)
def schema(out: str) -> None:
    """Export Pydantic JSON Schemas to the schema/ directory."""
    from pycodegraph.model import Annotations, CallsFile, Project

    out_path = pathlib.Path(out)
    out_path.mkdir(parents=True, exist_ok=True)

    exports = {
        "structure.schema.json": Project,
        "calls.schema.json": CallsFile,
        "annotations.schema.json": Annotations,
    }

    for filename, model_cls in exports.items():
        schema_dict = model_cls.model_json_schema()
        (out_path / filename).write_text(
            json.dumps(schema_dict, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        click.echo(f"Wrote {out_path / filename}")

    click.echo("Schema export complete.")


if __name__ == "__main__":
    main()
