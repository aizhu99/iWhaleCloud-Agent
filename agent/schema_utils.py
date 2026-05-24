from __future__ import annotations

from typing import Any


def validate_schema(schema: dict[str, Any], payload: Any, path: str = "$") -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    schema_type = schema.get("type")

    if schema_type == "object":
        if not isinstance(payload, dict):
            return [{"field": path, "message": f"Expected object but got {type(payload).__name__}"}]
        required = schema.get("required", [])
        for key in required:
            if key not in payload:
                errors.append({"field": f"{path}.{key}", "message": "Missing required field"})
        properties = schema.get("properties", {})
        if schema.get("additionalProperties", True) is False:
            for key in payload.keys():
                if key not in properties:
                    errors.append({"field": f"{path}.{key}", "message": "Unexpected field"})
        for key, value in payload.items():
            if key in properties:
                errors.extend(validate_schema(properties[key], value, f"{path}.{key}"))
        return errors

    if schema_type == "array":
        if not isinstance(payload, list):
            return [{"field": path, "message": f"Expected array but got {type(payload).__name__}"}]
        item_schema = schema.get("items", {})
        min_items = schema.get("minItems")
        if min_items is not None and len(payload) < min_items:
            errors.append({"field": path, "message": f"Expected at least {min_items} items"})
        for index, item in enumerate(payload):
            errors.extend(validate_schema(item_schema, item, f"{path}[{index}]"))
        return errors

    if schema_type == "string":
        if not isinstance(payload, str):
            return [{"field": path, "message": f"Expected string but got {type(payload).__name__}"}]
        min_length = schema.get("minLength")
        if min_length is not None and len(payload) < min_length:
            errors.append({"field": path, "message": f"Expected length >= {min_length}"})
        if "enum" in schema and payload not in schema["enum"]:
            errors.append({"field": path, "message": f"Expected one of {schema['enum']}"})
        if "const" in schema and payload != schema["const"]:
            errors.append({"field": path, "message": f"Expected constant value {schema['const']}"})
        return errors

    if schema_type == "integer":
        if not isinstance(payload, int) or isinstance(payload, bool):
            return [{"field": path, "message": f"Expected integer but got {type(payload).__name__}"}]
        minimum = schema.get("minimum")
        if minimum is not None and payload < minimum:
            errors.append({"field": path, "message": f"Expected value >= {minimum}"})
        return errors

    if schema_type == "boolean":
        if not isinstance(payload, bool):
            return [{"field": path, "message": f"Expected boolean but got {type(payload).__name__}"}]
        return errors

    if "enum" in schema and payload not in schema["enum"]:
        errors.append({"field": path, "message": f"Expected one of {schema['enum']}"})
    if "const" in schema and payload != schema["const"]:
        errors.append({"field": path, "message": f"Expected constant value {schema['const']}"})
    return errors
