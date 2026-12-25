"""Command-line interface for pycodegraph."""

import json
import pathlib

import click
from dotenv import find_dotenv, load_dotenv

from pycodegraph.renderer import EMITTERS
from pycodegraph.renderer import render as render_diagrams


@click.group()
@click.version_option()
def main() -> None:
    """pycodegraph - Static Python code analysis with LLM-generated summaries and diagram rendering."""
    # Search from the current directory upwards. Variables already set in the real environment win over .env.
    load_dotenv(find_dotenv(usecwd=True), override=False)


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
@click.option("--base-url", help="Base URL for LMStudio (default: http://localhost:1234) or Gemini")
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
    from pycodegraph.annotator.providers.gemini import GeminiProvider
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
        elif provider == "gemini":
            model = "gemini-2.5-flash"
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
        elif provider == "gemini":
            llm_provider = GeminiProvider(
                model=model,
                base_url=base_url,
            )
        else:
            click.secho(f"Error: Provider '{provider}' not yet implemented", fg="red", err=True)
            click.echo("Currently supported: lmstudio, gemini")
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
@click.option("--format", "fmt", type=click.Choice(sorted(EMITTERS)), default="mermaid",
              help="Output format (default: mermaid)")
@click.option("--diagram", type=click.Choice(["class", "sequence", "all"]), default="all",
              help="Diagram type to generate (default: all)")
@click.option("--entry", help="Entry point for the sequence diagram (function id such as pkg.mod.Class.method)")
@click.option("--depth", type=click.IntRange(min=1), default=3,
              help="Maximum call depth in the sequence diagram (default: 3)")
@click.option("--participants", type=click.Choice(["class", "module"]), default="class",
              help="What a sequence lifeline stands for (default: class)")
@click.option("--summaries", is_flag=True, help="Add summaries from annotations.json as notes in the sequence diagram")
@click.option("--include-builtins", is_flag=True, help="Show calls of Python builtins in the sequence diagram")
@click.option("--include-unresolved", is_flag=True, help="Show unresolved calls in the sequence diagram")
@click.option("--output", type=click.Path(),
              help="Output file, or directory with --diagram all (default: stdout)")
@click.option("--verbose", is_flag=True, help="Enable verbose logging")
def render(input_dir: str, fmt: str, diagram: str, entry: str | None, depth: int, participants: str,
           summaries: bool, include_builtins: bool, include_unresolved: bool,
           output: str | None, verbose: bool) -> None:
    """Render diagrams from structure.json, calls.json and (optionally) annotations.json."""
    import logging

    logging.basicConfig(level=logging.DEBUG if verbose else logging.WARNING)

    if diagram == "sequence" and not entry:
        raise click.UsageError("--entry is required for --diagram sequence")
    if diagram == "all" and not entry:
        click.secho("Warning: no --entry given, skipping the sequence diagram", fg="yellow", err=True)

    try:
        rendered = render_diagrams(
            input_dir,
            format=fmt,
            diagram=diagram,
            entry=entry,
            depth=depth,
            participants=participants,
            summaries=summaries,
            include_builtins=include_builtins,
            include_unresolved=include_unresolved,
        )
    except (FileNotFoundError, ValueError) as e:
        click.secho(f"Error during rendering: {e}", fg="red", err=True)
        if verbose:
            import traceback
            traceback.print_exc()
        raise click.Abort() from e

    if output is None:
        click.echo("\n".join(item.text for item in rendered), nl=False)
        return

    out_path = pathlib.Path(output)
    if diagram == "all":
        out_path.mkdir(parents=True, exist_ok=True)
        for item in rendered:
            (out_path / item.name).write_text(item.text, encoding="utf-8")
            click.echo(f"Written to: {out_path / item.name}", err=True)
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered[0].text, encoding="utf-8")
        click.echo(f"Written to: {out_path}", err=True)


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
