"""Error codes shared by every worker.

The upper agent must be able to decide its next move from the exit code alone.
"""

OK = "OK"
SCHEMA_FAIL = "SCHEMA_FAIL"
ESCALATE = "ESCALATE"
NO_INPUT = "NO_INPUT"
OLLAMA_DOWN = "OLLAMA_DOWN"

EXIT = {
    OK: 0,
    SCHEMA_FAIL: 2,
    ESCALATE: 3,
    NO_INPUT: 4,
    OLLAMA_DOWN: 5,
}


class PoomError(Exception):
    """Base for errors that map onto an exit code."""

    code = SCHEMA_FAIL

    def __init__(self, reason=""):
        super().__init__(reason)
        self.reason = reason

    @property
    def exit_code(self):
        return EXIT[self.code]


class NoInput(PoomError):
    code = NO_INPUT


class OllamaDown(PoomError):
    code = OLLAMA_DOWN


class SchemaFail(PoomError):
    code = SCHEMA_FAIL


class Escalate(PoomError):
    code = ESCALATE
