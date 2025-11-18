"""Output parsing utilities."""

import json
import re
from typing import Any, Dict, List, Optional, Tuple


def extract_code_blocks(text: str, language: Optional[str] = None) -> List[Dict[str, str]]:
    """
    Extract code blocks from markdown-formatted text.

    Args:
        text: Input text
        language: Filter by language (None = all languages)

    Returns:
        List of dicts with 'language' and 'code' keys
    """
    pattern = r"```(\w+)?\n(.*?)\n```"
    matches = re.finditer(pattern, text, re.DOTALL)

    blocks = []
    for match in matches:
        lang = match.group(1) or "text"
        code = match.group(2)

        if language is None or lang.lower() == language.lower():
            blocks.append({"language": lang, "code": code})

    return blocks


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """
    Extract JSON object from text.

    Args:
        text: Input text

    Returns:
        Parsed JSON object or None
    """
    # Try to find JSON object
    json_pattern = r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}"
    matches = re.finditer(json_pattern, text, re.DOTALL)

    for match in matches:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            continue

    # Try to parse the whole text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def parse_tool_call(text: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    """
    Parse tool call from text.

    Expected format:
    Action: tool_name
    Action Input: {"param": "value"}

    Args:
        text: Input text

    Returns:
        Tuple of (tool_name, parameters) or None
    """
    # Extract tool name
    tool_match = re.search(r"Action:\s*(\w+)", text, re.IGNORECASE)
    if not tool_match:
        return None

    tool_name = tool_match.group(1)

    # Extract parameters
    param_match = re.search(
        r"Action Input:\s*(\{.+?\}|\[.+?\]|.+?)(?=\n\w+:|$)",
        text,
        re.DOTALL | re.IGNORECASE,
    )

    if not param_match:
        return tool_name, {}

    param_str = param_match.group(1).strip()

    # Try to parse as JSON
    try:
        params = json.loads(param_str)
        if isinstance(params, dict):
            return tool_name, params
        else:
            return tool_name, {"value": params}
    except json.JSONDecodeError:
        # Treat as simple string
        return tool_name, {"query": param_str}


def parse_react_response(text: str) -> Dict[str, Any]:
    """
    Parse ReAct-formatted response.

    Args:
        text: Response text

    Returns:
        Dict with thought, action, action_input, and final_answer
    """
    result = {
        "thought": None,
        "action": None,
        "action_input": None,
        "final_answer": None,
    }

    # Extract thought
    thought_match = re.search(
        r"Thought:\s*(.+?)(?=\n(?:Action|Final Answer):|$)", text, re.DOTALL
    )
    if thought_match:
        result["thought"] = thought_match.group(1).strip()

    # Extract final answer
    final_match = re.search(r"Final Answer:\s*(.+)", text, re.DOTALL)
    if final_match:
        result["final_answer"] = final_match.group(1).strip()
        return result

    # Extract action and input
    tool_call = parse_tool_call(text)
    if tool_call:
        result["action"], result["action_input"] = tool_call

    return result


def truncate_text(text: str, max_length: int = 1000, suffix: str = "...") -> str:
    """
    Truncate text to maximum length.

    Args:
        text: Input text
        max_length: Maximum length
        suffix: Suffix to add when truncated

    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text

    return text[: max_length - len(suffix)] + suffix


def clean_whitespace(text: str) -> str:
    """
    Clean excessive whitespace from text.

    Args:
        text: Input text

    Returns:
        Cleaned text
    """
    # Replace multiple spaces with single space
    text = re.sub(r" +", " ", text)

    # Replace multiple newlines with double newline
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()
