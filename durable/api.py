"""Local-only run control API; no authentication is provided by KnowledgeOS."""
from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from typing import Literal

from durable.engine import Conflict, Engine, RunState
from durable.adapters import KnowledgeBackend

router = APIRouter(prefix="/runs", tags=["durable runs"])


@lru_cache(maxsize=1)
def _engine(graph, path):
    return Engine(path, KnowledgeBackend(graph.retrieval_agent, graph.reasoning_agent.llm_client))


def get_engine():
    from api.dependencies import get_knowledge_service
    from config.settings import settings
    service = get_knowledge_service()
    if not service.graph:
        raise HTTPException(503, "Knowledge graph unavailable")
    return _engine(service.graph, settings.durable_db_path)


class CreateRun(BaseModel):
    query: str = Field(min_length=1, max_length=5000)
    task: Literal["auto", "direct", "knowledge", "action"] = "auto"
    mode: Literal["adaptive", "single"] = "adaptive"
    budget: int = Field(default=8, ge=1, le=30)


class Approval(BaseModel):
    approve: bool


def call(operation, *args, **kwargs):
    try:
        return operation(*args, **kwargs)
    except KeyError:
        raise HTTPException(404, "Run not found")
    except Conflict as exc:
        raise HTTPException(409, str(exc))
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@router.post("", response_model=RunState, status_code=201)
def create(request: CreateRun, engine=Depends(get_engine)):
    return call(engine.create, **request.model_dump())


@router.get("/{run_id}", response_model=RunState)
def status(run_id: str, engine=Depends(get_engine)):
    return call(engine.get, run_id)


@router.post("/{run_id}/resume", response_model=RunState)
def resume(run_id: str, max_steps: int = 30, engine=Depends(get_engine)):
    return call(engine.resume, run_id, max_steps=max_steps)


@router.post("/{run_id}/approval", response_model=RunState)
def approval(run_id: str, request: Approval, engine=Depends(get_engine)):
    return call(engine.decide, run_id, request.approve)


@router.get("/{run_id}/trace")
def trace(run_id: str, engine=Depends(get_engine)):
    return call(engine.trace, run_id)
