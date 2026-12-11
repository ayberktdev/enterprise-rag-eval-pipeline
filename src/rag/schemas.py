from pydantic import BaseModel, ConfigDict, Field, model_validator


class RetrievedChunk(BaseModel):
    chunk_id: str
    content: str
    source: str
    page: int | None = None
    chunk_index: int = Field(..., ge=0)
    score: float


class Citation(BaseModel):
    chunk_id: str
    source: str
    page: int | None = None
    quote: str = Field(..., min_length=1, max_length=300)


class AnswerResponse(BaseModel):
    answer: str = Field(..., min_length=1)
    citations: list[Citation] = Field(default_factory=list)
    grounded: bool
    cache_hit: bool = False

    @model_validator(mode="after")
    def validate_grounding_contract(self) -> "AnswerResponse":
        if self.grounded and not self.citations:
            raise ValueError("A grounded answer must include at least one citation.")
        if not self.grounded and self.citations:
            raise ValueError("An ungrounded answer must not include citations.")
        return self


class QueryRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "question": "What triggers error ERR-4092 and what HTTP status does it return?"
            }
        }
    )

    question: str = Field(..., min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    source_filter: str | None = None


class IngestRequest(BaseModel):
    path: str = "data"


class IngestResponse(BaseModel):
    documents_loaded: int
    chunks_indexed: int
    collection: str
