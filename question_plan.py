"""第七步：仅让通过校验的研究问题进入工作流。"""

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ResearchQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    question: str = Field(min_length=1)
    suggested_source: str = Field(min_length=1)


class QuestionPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    items: list[ResearchQuestion] = Field(min_length=3, max_length=3)

    @field_validator("items")
    @classmethod
    def reject_duplicates(cls, items: list[ResearchQuestion]) -> list[ResearchQuestion]:
        # 忽略大小写、空白和末尾问号，避免把同一句话算两次。
        seen = set()
        for item in items:
            key = "".join(item.question.split()).casefold().rstrip("?？")
            if not key or key in seen:
                raise ValueError("问题不能为空或重复")
            seen.add(key)
        return items
