"""Main annotation orchestration - bottom-up processing."""

from __future__ import annotations

import logging
from pathlib import Path

from pycodegraph.annotator.cache import AnnotationCache
from pycodegraph.annotator.context import extract_docstring, get_entity_source
from pycodegraph.annotator.prompt import PROMPT_VERSION, build_context, get_system_prompt
from pycodegraph.annotator.providers.base import LLMProvider
from pycodegraph.model import AnnotationEntry, Annotations, CallsFile, Project

logger = logging.getLogger(__name__)


def collect_function_ids(project: Project) -> list[str]:
    """Collect all function and method IDs from the project.

    Parameters
    ----------
    project : Project
        Analyzed project structure

    Returns
    -------
    list[str]
        List of all function/method IDs
    """
    entity_ids = []

    for module in project.modules:
        # Add module-level functions
        for func in module.functions:
            entity_ids.append(func.id)

        # Add class methods
        for cls in module.classes:
            for method in cls.methods:
                entity_ids.append(method.id)

    return entity_ids


def build_call_graph(calls_file: CallsFile) -> dict[str, list[str]]:
    """Build a mapping of function ID to list of callee IDs.

    Parameters
    ----------
    calls_file : CallsFile
        Call sequences

    Returns
    -------
    dict[str, list[str]]
        Mapping of function_id -> [callee_ids]
    """
    call_graph: dict[str, list[str]] = {}

    for sequence in calls_file.root:
        callees = []
        for call in sequence.calls:
            if call.resolved_target:
                callees.append(call.resolved_target)
        call_graph[sequence.function_id] = callees

    return call_graph


def topological_sort(
    entity_ids: list[str], call_graph: dict[str, list[str]]
) -> list[str]:
    """Sort entities bottom-up (leaf functions first) using topological sort.

    Parameters
    ----------
    entity_ids : list[str]
        All entity IDs to sort
    call_graph : dict[str, list[str]]
        Mapping of caller -> callees

    Returns
    -------
    list[str]
        Sorted entity IDs (bottom-up: callees before callers)
    """
    # Build reverse dependency graph (callee -> callers)
    dependents: dict[str, set[str]] = {eid: set() for eid in entity_ids}
    dependencies: dict[str, set[str]] = {eid: set() for eid in entity_ids}

    for caller, callees in call_graph.items():
        if caller not in dependencies:
            dependencies[caller] = set()

        for callee in callees:
            if callee in entity_ids:  # Only track internal calls
                dependencies[caller].add(callee)
                if callee not in dependents:
                    dependents[callee] = set()
                dependents[callee].add(caller)

    # Kahn's algorithm for topological sort
    # Start with nodes that have no dependencies (leaf functions)
    queue = [eid for eid in entity_ids if not dependencies.get(eid, set())]
    sorted_entities = []

    while queue:
        # Process node with no dependencies
        current = queue.pop(0)
        sorted_entities.append(current)

        # Remove this node from dependencies of its dependents
        for dependent in dependents.get(current, set()):
            dependencies[dependent].discard(current)
            if not dependencies[dependent]:
                queue.append(dependent)

    # If there are cycles or orphaned nodes, add remaining entities
    remaining = set(entity_ids) - set(sorted_entities)
    sorted_entities.extend(sorted(remaining))

    return sorted_entities


def annotate_project(
    input_dir: Path,
    provider: LLMProvider,
    lang: str = "cs",
    use_cache: bool = True,
    refresh_cache: bool = False,
    dry_run: bool = False,
) -> Annotations:
    """Generate LLM annotations for a project.

    Parameters
    ----------
    input_dir : Path
        Directory containing structure.json and calls.json
    provider : LLMProvider
        LLM provider instance
    lang : str
        Language code for summaries (default: "cs")
    use_cache : bool
        Whether to use cache (default: True)
    refresh_cache : bool
        Whether to refresh all cache entries (default: False)
    dry_run : bool
        If True, show what would be processed without making API calls

    Returns
    -------
    Annotations
        Generated annotations
    """
    # Load structure.json
    structure_file = input_dir / "structure.json"
    if not structure_file.exists():
        raise FileNotFoundError(f"structure.json not found in {input_dir}")

    project = Project.model_validate_json(structure_file.read_text(encoding="utf-8"))
    logger.info(f"Loaded project with {len(project.modules)} modules")

    # Load calls.json (if it exists)
    calls_file_path = input_dir / "calls.json"
    if calls_file_path.exists():
        calls_file = CallsFile.model_validate_json(
            calls_file_path.read_text(encoding="utf-8")
        )
        call_graph = build_call_graph(calls_file)
        logger.info(f"Loaded call graph with {len(calls_file.root)} sequences")
    else:
        logger.warning("calls.json not found, proceeding without call information")
        call_graph = {}

    # Collect all function/method IDs
    entity_ids = collect_function_ids(project)
    logger.info(f"Found {len(entity_ids)} entities to annotate")

    # Sort entities bottom-up
    sorted_ids = topological_sort(entity_ids, call_graph)
    logger.info("Sorted entities for bottom-up processing")

    # Initialize cache
    cache = AnnotationCache() if use_cache else None
    if refresh_cache:
        # Clear first; with the cache still enabled, fresh summaries are written back
        logger.info("Refresh mode: clearing cache")
        (cache or AnnotationCache()).clear()

    # Initialize annotations
    annotations = Annotations(
        model=provider.model, prompt_version=PROMPT_VERSION, lang=lang, entries={}
    )

    # Get system prompt
    system_prompt = get_system_prompt(lang)

    # Process entities bottom-up
    source_root = Path(project.root)
    summaries: dict[str, str] = {}

    for i, entity_id in enumerate(sorted_ids, 1):
        logger.info(f"[{i}/{len(sorted_ids)}] Processing {entity_id}")

        # Find the module containing this entity
        module = None
        for mod in project.modules:
            # Check if entity belongs to this module
            if any(f.id == entity_id for f in mod.functions) or any(
                m.id == entity_id for c in mod.classes for m in c.methods
            ):
                module = mod
                break

        if not module:
            logger.warning(f"Could not find module for {entity_id}, skipping")
            continue

        # Get source code and signature
        entity_type, signature, source_code = get_entity_source(
            entity_id, module, source_root
        )

        if not source_code:
            logger.warning(f"No source code found for {entity_id}, skipping")
            continue

        # Extract docstring
        docstring = extract_docstring(source_code)

        # Get callee summaries if available
        callees = call_graph.get(entity_id, [])
        callee_summaries = {
            cid: summaries[cid] for cid in callees if cid in summaries
        }

        # Check cache
        if cache:
            cached = cache.get(
                entity_id,
                source_code,
                PROMPT_VERSION,
                provider.model,
                callees,
            )
            if cached:
                summary, cache_hash = cached
                summaries[entity_id] = summary
                annotations.entries[entity_id] = AnnotationEntry(
                    summary=summary, hash=cache_hash
                )
                logger.info(f"  [CACHE HIT] {entity_id}")
                continue

        # Build context
        context = build_context(
            entity_id=entity_id,
            entity_type=entity_type,
            signature=signature,
            docstring=docstring,
            source_code=source_code,
            callees=callees,
            callee_summaries=callee_summaries if callee_summaries else None,
        )

        if dry_run:
            logger.info(f"  [DRY RUN] Would generate summary for {entity_id}")
            logger.debug(f"Context:\n{context[:200]}...")
            continue

        # Generate summary
        try:
            summary = provider.generate_with_retry(system_prompt, context)
            summaries[entity_id] = summary

            # Cache the result
            cache_hash = ""
            if cache:
                cache_hash = cache.set(
                    entity_id,
                    source_code,
                    PROMPT_VERSION,
                    provider.model,
                    summary,
                    callees,
                )

            annotations.entries[entity_id] = AnnotationEntry(
                summary=summary, hash=cache_hash
            )
            logger.info(f"  [OK] Generated summary for {entity_id}")

        except Exception as e:
            logger.error(f"  [FAILED] {entity_id}: {e}")
            # Continue processing other entities

    logger.info(
        f"Annotation complete: {len(annotations.entries)}/{len(entity_ids)} entities"
    )

    return annotations
