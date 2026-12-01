from pydantic import BaseModel, ConfigDict


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    input: str
    reference: str | list[str]  # expected answer text, or relevant doc ids for retrieval
    tags: dict[str, str] = {}


class Output(BaseModel):
    text: str = ""
    retrieved: list[str] = []  # doc ids, best first
    contexts: list[str] = []  # passages the answer was based on
    refused: bool = False
    latency_ms: float | None = None
    tokens: int | None = None


class Score(BaseModel):
    value: float
    passed: bool
    reason: str = ""


class RunResult(BaseModel):
    """One case's outcome within a run."""

    case_id: str
    tags: dict[str, str] = {}  # copied from the case so reports can slice without the dataset
    output: Output
    scores: dict[str, Score]  # evaluator name -> score
