from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.service import retrieval_service
from backend.service.retrieval.multi_fusion import answer_multi_fusion, build_multi_fusion_preview
from backend.service.workflows.research_workflow import RetrievalStrategy

router = APIRouter()


class RetrieveRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str = Field(min_length=1, max_length=1000, examples=["两家店的拿铁实际各付多少钱？"])
    strategy: RetrievalStrategy = Field(
        default="rerank", description="vector 向量，keyword 关键词，hybrid 混合，rerank 混合后重排序",
    )
    top_k: int = Field(default=3, ge=1, le=20, strict=True, description="最多返回几块资料")
    document_id: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{32}$", description="留空检索所有已入库文档",
    )


@router.post("/research/retrieve", summary="用自然语言检索本机已入库的文档，返回原文和出处")
async def retrieve(request: RetrieveRequest):
    return await retrieval_service.retrieve(**request.model_dump())


class AnswerRequest(RetrieveRequest):
    top_k: int = Field(default=5, ge=1, le=20, strict=True, description="最多检索几块资料，默认五块")
    confirm_cost: bool = Field(
        default=False, strict=True, description="同意本次把问题及检索到的编号原文发给 DeepSeek 并消耗额度",
    )


@router.post("/research/answer", summary="知识库问答，默认只在本机预览，确认后发送问题与资料给 DeepSeek")
async def answer_from_knowledge(request: AnswerRequest):
    return await retrieval_service.answer(**request.model_dump())


class FusionRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str = Field(min_length=1, max_length=1000, description="用于本地检索、统一排序和问答的完整问题")
    web_query: str = Field(min_length=1, max_length=400, description="单独填写的公开搜索词，仅此字段发给 Tavily")
    document_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$", description="留空检索所有已入库文档")
    top_k: int = Field(default=5, ge=2, le=8, strict=True, description="最多选几段，尽量保留两种来源")
    confirm_search: bool = Field(default=False, strict=True, description="确认仅发送公开搜索词做一次基础搜索")


class FusionConfirmation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preview_id: str = Field(pattern=r"^[0-9a-f]{32}$", description="双来源预览返回的一次性编号，最长有效十五分钟")
    confirm_cost: bool = Field(default=False, strict=True, description="确认把预览中的问题和编号资料发给 DeepSeek")


class MultiFusionQuestion(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question_id: int = Field(ge=1, le=3, strict=True, description="沿用拆题返回的原始题号，1 至 3")
    question: str = Field(min_length=1, max_length=1000, description="完整问题，用于本地检索、排序和问答")
    web_query: str = Field(min_length=1, max_length=400, description="仅此字段的公开搜索词会发给 Tavily")
    document_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$", description="本题指定的本地文档；留空用请求级默认值")


class MultiFusionRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    topic: str = Field(min_length=1, max_length=200, description="本轮研究主题")
    questions: list[MultiFusionQuestion] = Field(min_length=3, max_length=3, description="固定三个问题，各自配对公开搜索词")
    document_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$", description="三个问题共同默认的本地文档编号，可被题目单独覆盖")
    top_k: int = Field(default=5, ge=2, le=8, strict=True, description="每题最多选几段，尽量保留两种来源")
    confirm_search: bool = Field(default=False, strict=True, description="确认仅把去重后的公开搜索词发给 Tavily，同一词只搜一次")

    @field_validator("questions")
    @classmethod
    def distinct_question_ids_and_text(cls, questions: list[MultiFusionQuestion]) -> list[MultiFusionQuestion]:
        if len({item.question_id for item in questions}) != 3:
            raise ValueError("三个问题的 question_id 必须各不相同")
        seen = set()
        for item in questions:
            key = "".join(item.question.split()).casefold().rstrip("?？")
            if not key or key in seen:
                raise ValueError("问题不能为空或重复")
            seen.add(key)
        return questions


@router.post("/research/fusion", summary="多来源检索与融合预览，默认不联网，始终不调用问答模型")
async def fusion_preview(request: FusionRequest):
    return await retrieval_service.fusion(**request.model_dump())


@router.post("/research/fusion/answer", summary="确认已预览的双来源资料，生成并校验回答，不再联网搜索")
async def fusion_answer(request: FusionConfirmation):
    return await retrieval_service.confirm(**request.model_dump())


@router.post("/research/multi-fusion", summary="多问题逐题融合预览：每题独立证据，同一公开词只搜一次，默认不联网")
async def run_multi_fusion(request: MultiFusionRequest):
    return await build_multi_fusion_preview(**request.model_dump())


@router.post("/research/multi-fusion/answer", summary="确认逐题预览后生成并校验回答，不再联网搜索")
def multi_fusion_answer(request: FusionConfirmation):
    return answer_multi_fusion(request.preview_id, request.confirm_cost)
