"""Prompt template for LLM-generated summaries."""

# Prompt version - increment when changing the prompt to invalidate cache
PROMPT_VERSION = "v1"


def get_system_prompt(lang: str = "cs") -> str:
    """Get the system prompt for generating code summaries.

    Parameters
    ----------
    lang : str
        Language code for the summary (default: "cs" for Czech)

    Returns
    -------
    str
        System prompt text
    """
    if lang == "cs":
        return """Jsi expert na analýzu Python kódu. Tvým úkolem je vytvořit stručné shrnutí dané funkce nebo třídy.

DŮLEŽITÉ INSTRUKCE:
1. Piš v češtině
2. Délka: maximálně 1-2 věty
3. Zaměř se na ÚČEL (proč tento kód existuje), ne na implementaci (jak to dělá)
4. Neopisuj kód řádek po řádku
5. Používej aktivní formulace (např. "Zpracovává data" místo "Tato funkce zpracovává data")
6. Vrať výsledek jako JSON objekt s klíčem "summary"

PŘÍKLADY:
- Dobrý: "Validuje uživatelský vstup a vrací chybové zprávy pro neplatná pole."
- Špatný: "Tato funkce nejprve kontroluje, zda je vstup None, pak iteruje přes pole a pro každé pole..."

FORMÁT ODPOVĚDI (JSON):
{"summary": "Zde je shrnutí..."}
"""
    else:  # English
        return """You are an expert at analyzing Python code. Your task is to create a concise summary of the given \
function or class.

IMPORTANT INSTRUCTIONS:
1. Write in English
2. Length: maximum 1-2 sentences
3. Focus on PURPOSE (why this code exists), not implementation (how it works)
4. Do not paraphrase the code line by line
5. Use active voice (e.g., "Processes data" instead of "This function processes data")
6. Return the result as a JSON object with a "summary" key

EXAMPLES:
- Good: "Validates user input and returns error messages for invalid fields."
- Bad: "This function first checks if the input is None, then iterates over fields and for each field..."

RESPONSE FORMAT (JSON):
{"summary": "Summary goes here..."}
"""


def build_context(
    entity_id: str,
    entity_type: str,
    signature: str | None,
    docstring: str | None,
    source_code: str | None,
    callees: list[str] | None = None,
    callee_summaries: dict[str, str] | None = None,
) -> str:
    """Build context information for an entity.

    Parameters
    ----------
    entity_id : str
        Fully qualified ID of the entity
    entity_type : str
        Type of entity ("function", "method", "class", "module")
    signature : str | None
        Function/method signature
    docstring : str | None
        Docstring of the entity
    source_code : str | None
        Source code of the entity
    callees : list[str] | None
        List of function/method IDs that this entity calls
    callee_summaries : dict[str, str] | None
        Summaries of callees (for bottom-up processing)

    Returns
    -------
    str
        Formatted context for LLM
    """
    parts = []

    parts.append(f"Entity ID: {entity_id}")
    parts.append(f"Type: {entity_type}")

    if signature:
        parts.append(f"\nSignature:\n{signature}")

    if docstring:
        parts.append(f"\nDocstring:\n{docstring}")

    if source_code:
        parts.append(f"\nSource Code:\n{source_code}")

    if callees and callee_summaries:
        parts.append("\nCalls to other functions:")
        for callee_id in callees:
            if callee_id in callee_summaries:
                parts.append(f"  - {callee_id}: {callee_summaries[callee_id]}")
            else:
                parts.append(f"  - {callee_id}")

    return "\n".join(parts)
