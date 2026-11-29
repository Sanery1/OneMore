"""用户记忆治理 API：查看、设置开关、局部删除与全量遗忘。"""
from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, Query, Request as HTTPRequest
from pydantic import BaseModel

router = APIRouter(prefix="/memory", tags=["Memory V2"])


class MemorySettingsUpdate(BaseModel):
    user_id: str = "anonymous"
    profile: Optional[bool] = None
    body_metrics: Optional[bool] = None
    health: Optional[bool] = None
    metric_auto_reuse: Optional[bool] = None


def _resolve_user_id(http_request: HTTPRequest, requested_user_id: str) -> str:
    account = getattr(http_request.state, "account", None)
    if account and account.get("user_id"):
        return account["user_id"]
    return requested_user_id


def _get_memory_service():
    import api.main as main_mod
    svc = getattr(main_mod, "_memory_v2", None)
    if svc is None:
        raise HTTPException(503, "Memory V2 服务未启用或未就绪")
    return svc


@router.get("")
async def get_user_memory(http_request: HTTPRequest, user_id: str = Query(default="anonymous", min_length=1)):
    """查看当前用户的活跃记忆、身体指标、历史情景卡片与开关配置。"""
    svc = _get_memory_service()
    uid = _resolve_user_id(http_request, user_id)
    return await svc.list_memory(uid)


@router.put("/settings")
async def update_memory_settings(body: MemorySettingsUpdate, http_request: HTTPRequest):
    """更新记忆开关（profile / body_metrics / health / metric_auto_reuse）。"""
    svc = _get_memory_service()
    uid = _resolve_user_id(http_request, body.user_id)
    prefs = {
        k: v
        for k, v in {
            "profile": body.profile,
            "body_metrics": body.body_metrics,
            "health": body.health,
            "metric_auto_reuse": body.metric_auto_reuse,
        }.items()
        if v is not None
    }
    return await svc.update_settings(uid, prefs)


@router.delete("")
async def forget_user_memory(
    http_request: HTTPRequest,
    user_id: str = Query(default="anonymous", min_length=1),
    scope: Literal["all", "facts", "profile", "health", "body_metrics", "episodes"] = Query(default="all"),
):
    """彻底遗忘指定范围记忆（递增 memory_epoch 阻断在途写入并级联清理缓存）。"""
    svc = _get_memory_service()
    uid = _resolve_user_id(http_request, user_id)
    return await svc.forget(uid, scope=scope)


@router.delete("/{fact_id}")
async def delete_single_fact(
    fact_id: str,
    http_request: HTTPRequest,
    user_id: str = Query(default="anonymous", min_length=1),
):
    """删除单条事实记忆（局部删除绝不误隐藏其他未删记忆）。"""
    svc = _get_memory_service()
    uid = _resolve_user_id(http_request, user_id)
    return await svc.forget(uid, fact_id=fact_id)
