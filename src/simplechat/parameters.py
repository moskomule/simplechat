"""Sampling parameters a chat can set, such as temperature and top-k.

A chat keeps only the parameters the user set. Any other is left to the model,
which uses the value from its Modelfile, or else Ollama's default.
"""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

# Values the user set, by Ollama option name, e.g. {"temperature": 0.7, "top_k": 20}.
type ParameterValues = dict[str, int | float]


@dataclass(frozen=True, slots=True)
class Parameter:
    # Ollama's option name, also the name of the form field.
    name: str
    label: str
    integer: bool = False
    minimum: int | None = None
    maximum: int | None = None
    # Ollama's OpenAI-compatible API forwards only some options and drops the rest.
    openai: bool = True

    def parse(self, text: str) -> int | float:
        """Read a value typed into the form; a ValueError says what is wrong, for the user."""
        try:
            value = float(text)
        except ValueError:
            raise ValueError(f"{self.label} must be a number") from None
        too_low = self.minimum is not None and value < self.minimum
        too_high = self.maximum is not None and value > self.maximum
        if not math.isfinite(value) or too_low or too_high:
            raise ValueError(f"{self.label} must be {self._range()}")
        if self.integer:
            if not value.is_integer():
                raise ValueError(f"{self.label} must be a whole number")
            return int(value)
        return value

    def _range(self) -> str:
        if self.minimum is not None and self.maximum is not None:
            return f"between {self.minimum} and {self.maximum}"
        if self.minimum is not None:
            return f"at least {self.minimum}"
        return "a finite number"


PARAMETERS = (
    Parameter("temperature", "Temperature", minimum=0),
    Parameter("top_p", "Top-p", minimum=0, maximum=1),
    Parameter("top_k", "Top-k", integer=True, minimum=0, openai=False),
    Parameter("min_p", "Min-p", minimum=0, maximum=1, openai=False),
    Parameter("presence_penalty", "Presence penalty", minimum=-2, maximum=2),
    Parameter("repeat_penalty", "Repeat penalty", minimum=0, openai=False),
    # The upper bound fits the seed type of every Ollama runner.
    Parameter("seed", "Seed", integer=True, minimum=0, maximum=2**31 - 1),
    Parameter("num_ctx", "Context length", integer=True, minimum=1, openai=False),
)
OPENAI_PARAMETERS = tuple(parameter for parameter in PARAMETERS if parameter.openai)


def parse_form(parameters: Iterable[Parameter], form: Mapping[str, str]) -> ParameterValues:
    """Read the parameters' form fields; a blank field leaves its parameter to the model."""
    values: ParameterValues = {}
    for parameter in parameters:
        if text := form.get(parameter.name, "").strip():
            values[parameter.name] = parameter.parse(text)
    return values
