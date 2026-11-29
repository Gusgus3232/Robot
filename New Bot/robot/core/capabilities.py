"""Model the robot's actual sensors and actuators independently of task planning.

This module deliberately contains metadata only. It does not execute commands,
select behaviors, parse user goals, or provide an alternate hardware path.
"""

from dataclasses import dataclass
import json
import math
import re
from typing import Callable, Optional


_IDENTIFIER = re.compile(r"^[a-z][a-z0-9]*(?:[._-][a-z0-9]+)*$")
_VALUE_TYPES = {"number", "integer", "string", "boolean", "object", "array"}
_CAPABILITY_KINDS = {"sensor", "actuator", "state_feedback", "communication"}
_EVIDENCE_KINDS = {
    "sensor_observation",
    "derived_observation",
    "controller_state",
    "command_acknowledgement",
    "hardware_telemetry",
}


def _non_empty_text(value, field_name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _validate_numeric_bound(value, field_name):
    if value is not None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{field_name} must be numeric.")
        if not math.isfinite(float(value)):
            raise ValueError(f"{field_name} must be finite.")


@dataclass(frozen=True)
class CapabilityInput:
    """One input accepted by a physical or sensing capability."""

    name: str
    value_type: str
    description: str
    required: bool = True
    unit: Optional[str] = None
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    exclusive_minimum: bool = False
    default: object = None
    has_default: bool = False

    def __post_init__(self):
        _non_empty_text(self.name, "Input name")
        _non_empty_text(self.description, "Input description")
        if not isinstance(self.value_type, str) or self.value_type not in _VALUE_TYPES:
            raise ValueError(
                f"Unsupported input type {self.value_type!r}; "
                f"expected one of {sorted(_VALUE_TYPES)}."
            )
        if not isinstance(self.required, bool):
            raise TypeError("Input required flag must be boolean.")
        if self.unit is not None:
            _non_empty_text(self.unit, "Input unit")
        _validate_numeric_bound(self.minimum, "Input minimum")
        _validate_numeric_bound(self.maximum, "Input maximum")
        if self.minimum is not None and self.maximum is not None:
            if self.minimum > self.maximum:
                raise ValueError("Input minimum cannot exceed maximum.")
        if not isinstance(self.has_default, bool):
            raise TypeError("Input has_default flag must be boolean.")
        if not isinstance(self.exclusive_minimum, bool):
            raise TypeError("Input exclusive_minimum flag must be boolean.")
        if self.exclusive_minimum and self.minimum is None:
            raise ValueError("exclusive_minimum requires a minimum bound.")
        if self.exclusive_minimum and self.maximum is not None and self.minimum == self.maximum:
            raise ValueError("An exclusive minimum cannot equal the maximum bound.")
        if (self.minimum is not None or self.maximum is not None) and (
            self.value_type not in {"number", "integer"}
        ):
            raise ValueError("Only numeric inputs may declare numeric bounds.")
        if self.has_default:
            value = self.default
            if self.value_type == "number":
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise TypeError("Numeric input default must be a number.")
                if not math.isfinite(float(value)):
                    raise ValueError("Numeric input default must be finite.")
            elif self.value_type == "integer":
                if not isinstance(value, int) or isinstance(value, bool):
                    raise TypeError("Integer input default must be an integer.")
            elif self.value_type == "string" and not isinstance(value, str):
                raise TypeError("String input default must be a string.")
            elif self.value_type == "boolean" and not isinstance(value, bool):
                raise TypeError("Boolean input default must be a boolean.")
            elif self.value_type == "object" and not isinstance(value, dict):
                raise TypeError("Object input default must be an object.")
            elif self.value_type == "array" and not isinstance(value, list):
                raise TypeError("Array input default must be an array.")
            try:
                json.dumps(value)
            except (TypeError, ValueError) as error:
                raise ValueError("Input default must be JSON-serializable.") from error
            if self.value_type in {"number", "integer"}:
                if self.minimum is not None:
                    if value < self.minimum or (
                        self.exclusive_minimum and value == self.minimum
                    ):
                        raise ValueError("Input default is below its allowed minimum.")
                if self.maximum is not None and value > self.maximum:
                    raise ValueError("Input default exceeds its allowed maximum.")
        elif self.default is not None:
            raise ValueError("Set has_default=True when declaring an input default.")

    def to_dict(self):
        result = {
            "name": self.name,
            "type": self.value_type,
            "description": self.description,
            "required": self.required,
        }
        if self.unit is not None:
            result["unit"] = self.unit
        if self.minimum is not None:
            result["minimum"] = self.minimum
        if self.maximum is not None:
            result["maximum"] = self.maximum
        if self.exclusive_minimum:
            result["exclusive_minimum"] = True
        if self.has_default:
            result["default"] = self.default
        return result



@dataclass(frozen=True)
class CapabilityOutput:
    """One typed value returned by a capability."""

    name: str
    value_type: str
    description: str
    unit: Optional[str] = None
    nullable: bool = False
    required: bool = True
    item_type: Optional[str] = None
    properties: tuple = ()

    def __post_init__(self):
        _non_empty_text(self.name, "Output name")
        _non_empty_text(self.description, "Output description")
        if not isinstance(self.value_type, str) or self.value_type not in _VALUE_TYPES:
            raise ValueError(f"Unsupported output type {self.value_type!r}.")
        if not isinstance(self.nullable, bool):
            raise TypeError("Output nullable flag must be boolean.")
        if not isinstance(self.required, bool):
            raise TypeError("Output required flag must be boolean.")
        if self.unit is not None:
            _non_empty_text(self.unit, "Output unit")
        if not isinstance(self.properties, tuple):
            raise TypeError("Output properties must be a tuple.")
        if any(not isinstance(item, CapabilityOutput) for item in self.properties):
            raise TypeError("Nested output properties must be CapabilityOutput instances.")
        property_names = [item.name for item in self.properties]
        if len(property_names) != len(set(property_names)):
            raise ValueError("Nested output property names must be unique.")
        if self.value_type == "array":
            if self.item_type not in _VALUE_TYPES:
                raise ValueError("Array outputs must declare a supported item_type.")
            if self.item_type == "object" and not self.properties:
                raise ValueError("Object arrays must describe their item properties.")
            if self.item_type != "object" and self.properties:
                raise ValueError("Only object arrays may declare item properties.")
        elif self.item_type is not None:
            raise ValueError("Only array outputs may declare item_type.")
        if self.value_type == "object" and not self.properties:
            raise ValueError("Object outputs must describe their properties.")
        if self.value_type not in {"object", "array"} and self.properties:
            raise ValueError("Only object outputs may declare properties.")

    def to_dict(self):
        result = {
            "name": self.name,
            "type": self.value_type,
            "description": self.description,
            "nullable": self.nullable,
            "required": self.required,
        }
        if self.unit is not None:
            result["unit"] = self.unit
        if self.item_type is not None:
            result["item_type"] = self.item_type
        if self.properties:
            result["properties"] = [item.to_dict() for item in self.properties]
        return result


@dataclass(frozen=True)
class CapabilityFeedback:
    """A feedback channel and the exact evidentiary meaning of its result."""

    name: str
    description: str
    evidence_kind: str
    supports: tuple
    limitations: tuple

    def __post_init__(self):
        _non_empty_text(self.name, "Feedback name")
        _non_empty_text(self.description, "Feedback description")
        if not isinstance(self.evidence_kind, str) or self.evidence_kind not in _EVIDENCE_KINDS:
            raise ValueError(
                f"Unsupported evidence kind {self.evidence_kind!r}."
            )
        if not isinstance(self.supports, tuple) or not isinstance(self.limitations, tuple):
            raise TypeError("Feedback supports and limitations must be tuples.")
        if not self.supports or not self.limitations:
            raise ValueError(
                "Feedback must state both what it supports and its limitations."
            )
        for item in self.supports:
            _non_empty_text(item, "Feedback support")
        for item in self.limitations:
            _non_empty_text(item, "Feedback limitation")

    def to_dict(self):
        return {
            "name": self.name,
            "description": self.description,
            "evidence_kind": self.evidence_kind,
            "supports": list(self.supports),
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True)
class CapabilityAvailability:
    """Live availability state for a registered body capability."""

    state: str
    reason: Optional[str] = None

    def __post_init__(self):
        if not isinstance(self.state, str) or self.state not in {"available", "unavailable", "unknown"}:
            raise ValueError(
                "Availability state must be available, unavailable, or unknown."
            )
        if self.reason is not None:
            _non_empty_text(self.reason, "Availability reason")
        if self.state in {"unavailable", "unknown"} and not self.reason:
            raise ValueError("Unavailable or unknown capabilities require a reason.")

    def to_dict(self):
        result = {"state": self.state}
        if self.reason:
            result["reason"] = self.reason
        return result



@dataclass(frozen=True)
class SubsystemDescriptor:
    """Inventory entry for a body subsystem, including absent subsystems."""

    identifier: str
    name: str
    domain: str
    description: str

    def __post_init__(self):
        if not isinstance(self.identifier, str) or not _IDENTIFIER.fullmatch(
            self.identifier
        ):
            raise ValueError("Subsystem identifier must be a stable lowercase identifier.")
        _non_empty_text(self.name, "Subsystem name")
        _non_empty_text(self.domain, "Subsystem domain")
        _non_empty_text(self.description, "Subsystem description")

    def to_dict(self, availability):
        if not isinstance(availability, CapabilityAvailability):
            raise TypeError("Availability must be a CapabilityAvailability.")
        return {
            "id": self.identifier,
            "name": self.name,
            "domain": self.domain,
            "description": self.description,
            "availability": availability.to_dict(),
        }


@dataclass(frozen=True)
class CapabilityDescriptor:
    """Goal-independent description of one body or sensing affordance."""

    identifier: str
    name: str
    kind: str
    interaction_mode: str
    domain: str
    description: str
    inputs: tuple
    outputs: tuple
    preconditions: tuple
    constraints: tuple
    possible_effects: tuple
    feedback: tuple
    implementation_ref: str

    def __post_init__(self):
        if not isinstance(self.identifier, str) or not _IDENTIFIER.fullmatch(
            self.identifier
        ):
            raise ValueError(
                "Capability identifier must be a stable lowercase dotted "
                "identifier, for example 'locomotion.differential_drive'."
            )
        _non_empty_text(self.name, "Capability name")
        if not isinstance(self.kind, str) or self.kind not in _CAPABILITY_KINDS:
            raise ValueError(
                f"Unsupported capability kind {self.kind!r}; "
                f"expected one of {sorted(_CAPABILITY_KINDS)}."
            )
        if not isinstance(self.interaction_mode, str) or self.interaction_mode not in {"command", "query", "event_stream"}:
            raise ValueError(
                "Interaction mode must be command, query, or event_stream."
            )
        _non_empty_text(self.domain, "Capability domain")
        _non_empty_text(self.description, "Capability description")
        _non_empty_text(self.implementation_ref, "Implementation reference")

        for field_name, values in (
            ("inputs", self.inputs),
            ("outputs", self.outputs),
            ("preconditions", self.preconditions),
            ("constraints", self.constraints),
            ("possible effects", self.possible_effects),
            ("feedback", self.feedback),
        ):
            if not isinstance(values, tuple):
                raise TypeError(f"Capability {field_name} must be a tuple.")

        if any(not isinstance(item, CapabilityInput) for item in self.inputs):
            raise TypeError("Capability inputs must be CapabilityInput instances.")
        if any(not isinstance(item, CapabilityOutput) for item in self.outputs):
            raise TypeError("Capability outputs must be CapabilityOutput instances.")
        output_names = [item.name for item in self.outputs]
        if len(output_names) != len(set(output_names)):
            raise ValueError("Capability output names must be unique.")
        input_names = [item.name for item in self.inputs]
        if len(input_names) != len(set(input_names)):
            raise ValueError("Capability input names must be unique.")
        if any(not isinstance(item, CapabilityFeedback) for item in self.feedback):
            raise TypeError(
                "Capability feedback must be CapabilityFeedback instances."
            )
        if not self.outputs:
            raise ValueError("Capabilities must document their output schema.")
        if not self.preconditions or not self.constraints or not self.possible_effects:
            raise ValueError(
                "Capabilities must document preconditions, constraints, "
                "and possible effects."
            )
        for item in self.preconditions:
            _non_empty_text(item, "Capability precondition")
        for item in self.constraints:
            _non_empty_text(item, "Capability constraint")
        for item in self.possible_effects:
            _non_empty_text(item, "Capability possible effect")
        if not self.feedback:
            raise ValueError("Capabilities must document their feedback.")

    def to_dict(self, availability):
        if not isinstance(availability, CapabilityAvailability):
            raise TypeError("Availability must be a CapabilityAvailability.")
        return {
            "id": self.identifier,
            "name": self.name,
            "kind": self.kind,
            "interaction_mode": self.interaction_mode,
            "domain": self.domain,
            "description": self.description,
            "inputs": [item.to_dict() for item in self.inputs],
            "outputs": [item.to_dict() for item in self.outputs],
            "preconditions": list(self.preconditions),
            "constraints": list(self.constraints),
            "possible_effects": list(self.possible_effects),
            "feedback": [item.to_dict() for item in self.feedback],
            "availability": availability.to_dict(),
            "implementation_ref": self.implementation_ref,
        }


class CapabilityRegistry:
    """Deterministic catalog of body capabilities with live availability checks.

    Availability providers are read-only callbacks. The registry never invokes
    capability implementations and therefore cannot become a second executor.
    """

    def __init__(self):
        self._entries = {}
        self._subsystems = {}

    def register(
        self,
        descriptor: CapabilityDescriptor,
        availability_provider: Optional[Callable[[], CapabilityAvailability]] = None,
        availability: Optional[CapabilityAvailability] = None,
    ):
        if not isinstance(descriptor, CapabilityDescriptor):
            raise TypeError("descriptor must be a CapabilityDescriptor.")
        if descriptor.identifier in self._entries:
            raise ValueError(
                f"Capability '{descriptor.identifier}' is already registered."
            )
        if availability_provider is not None and not callable(availability_provider):
            raise TypeError("Availability provider must be callable.")
        if availability is not None and not isinstance(
            availability, CapabilityAvailability
        ):
            raise TypeError("availability must be a CapabilityAvailability.")
        if availability_provider is not None and availability is not None:
            raise ValueError(
                "Provide either a live availability provider or a fixed availability."
            )
        if availability is None and availability_provider is None:
            availability = CapabilityAvailability(
                "unknown", "No live availability check is registered."
            )
        self._entries[descriptor.identifier] = (
            descriptor,
            availability_provider,
            availability,
        )

    def register_subsystem(
        self,
        descriptor: SubsystemDescriptor,
        availability_provider: Optional[Callable[[], CapabilityAvailability]] = None,
        availability: Optional[CapabilityAvailability] = None,
    ):
        if not isinstance(descriptor, SubsystemDescriptor):
            raise TypeError("descriptor must be a SubsystemDescriptor.")
        if descriptor.identifier in self._subsystems:
            raise ValueError(
                f"Subsystem '{descriptor.identifier}' is already registered."
            )
        if availability_provider is not None and not callable(availability_provider):
            raise TypeError("Availability provider must be callable.")
        if availability is not None and not isinstance(
            availability, CapabilityAvailability
        ):
            raise TypeError("availability must be a CapabilityAvailability.")
        if availability_provider is not None and availability is not None:
            raise ValueError(
                "Provide either a live availability provider or a fixed availability."
            )
        if availability is None and availability_provider is None:
            availability = CapabilityAvailability(
                "unknown", "No live availability check is registered."
            )
        self._subsystems[descriptor.identifier] = (
            descriptor,
            availability_provider,
            availability,
        )

    def _availability_for(self, provider, fixed):
        if provider is None:
            return fixed
        try:
            result = provider()
            if not isinstance(result, CapabilityAvailability):
                raise TypeError(
                    "Availability provider must return CapabilityAvailability."
                )
            return result
        except Exception as error:
            return CapabilityAvailability(
                "unknown",
                f"Availability check failed: {type(error).__name__}: {error}",
            )

    def snapshot(self):
        """Return a fresh, sorted, JSON-compatible body capability catalog."""
        capabilities = []
        for identifier in sorted(self._entries):
            descriptor, provider, fixed = self._entries[identifier]
            capabilities.append(
                descriptor.to_dict(self._availability_for(provider, fixed))
            )
        subsystems = []
        for identifier in sorted(self._subsystems):
            descriptor, provider, fixed = self._subsystems[identifier]
            subsystems.append(
                descriptor.to_dict(self._availability_for(provider, fixed))
            )
        return {
            "schema_version": 1,
            "subsystems": subsystems,
            "capabilities": capabilities,
        }

    def to_json(self):
        """Serialize the current catalog deterministically."""
        return json.dumps(
            self.snapshot(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

    def list_ids(self):
        return sorted(self._entries)
