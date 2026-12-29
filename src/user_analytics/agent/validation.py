"""Validate the JSON Schema subset used by the registered analysis tools."""

import json


MAX_ARGUMENT_BYTES = 8192
MAX_FIELD_NAME_LENGTH = 128


class ToolInputError(ValueError):
    """A safe error that may be returned to the model."""

    def __init__(self, code, message, *, details=None):
        super().__init__(message)
        self.code = code
        self.details = details


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate keys")
    return result


def _reject_constant(value):
    raise ValueError("Non-finite JSON number")


def parse_arguments(arguments, schema):
    """Accept an SDK arguments string or its already decoded JSON object."""
    if isinstance(arguments, str):
        try:
            if len(arguments) > MAX_ARGUMENT_BYTES or len(arguments.encode("utf-8")) > MAX_ARGUMENT_BYTES:
                raise ToolInputError("limit_exceeded", "Tool arguments exceed the size limit.")
        except UnicodeError:
            raise ToolInputError("invalid_arguments", "Tool arguments must be valid UTF-8.") from None
        try:
            arguments = json.loads(
                arguments, object_pairs_hook=_unique_object, parse_constant=_reject_constant
            )
        except (ValueError, RecursionError):
            raise ToolInputError("invalid_arguments", "Tool arguments must be a valid JSON object.") from None

    if not isinstance(arguments, dict):
        raise ToolInputError("invalid_arguments", "Tool arguments must be a JSON object.")

    properties = schema["properties"]
    if any(name not in properties for name in arguments):
        raise ToolInputError("invalid_arguments", "Tool arguments contain an unexpected parameter.")
    for name in schema["required"]:
        if name not in arguments:
            raise ToolInputError("invalid_arguments", f"Missing required parameter '{name}'.")

    result = {}
    for name, spec in properties.items():
        if name in arguments:
            result[name] = _validate_value(arguments[name], spec, name)
        elif "default" in spec:
            result[name] = spec["default"]
    return result


def _validate_value(value, spec, name):
    kind = spec["type"]
    if kind == "array":
        if type(value) is not list or not spec["minItems"] <= len(value) <= spec["maxItems"]:
            raise ToolInputError(
                "invalid_arguments",
                f"'{name}' must be an array with {spec['minItems']} to {spec['maxItems']} entries.",
            )
        items = [_validate_value(item, spec["items"], name) for item in value]
        if spec.get("uniqueItems") and len(set(items)) != len(items):
            raise ToolInputError("invalid_arguments", f"'{name}' must contain unique entries.")
        return items
    if kind == "string":
        if type(value) is not str:
            raise ToolInputError("invalid_arguments", f"'{name}' must contain text.")
        if "enum" in spec and value not in spec["enum"]:
            raise ToolInputError("invalid_arguments", f"'{name}' is outside the allowed choices.")
        if not spec.get("minLength", 0) <= len(value) <= spec.get("maxLength", MAX_FIELD_NAME_LENGTH):
            raise ToolInputError("invalid_arguments", f"'{name}' contains text of an invalid length.")
        return value
    if kind == "integer":
        if type(value) is not int or not spec["minimum"] <= value <= spec["maximum"]:
            raise ToolInputError(
                "invalid_arguments",
                f"'{name}' must be an integer from {spec['minimum']} to {spec['maximum']}.",
            )
        return value
    raise RuntimeError("Unsupported tool schema type.")
