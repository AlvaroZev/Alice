"""Localhost FastAPI service. The chat payload follows the OpenAI chat.completion shape."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.schemas import ChatRequest, FeedbackRequest, MemoryRequest, TrainingRequest
from app.core.config import AppConfig, load_config
from app.core.errors import AgentError, ConfirmationRequired
from app.core.services import AgentServices
from app.hardware import probe


def create_app(config: AppConfig | None = None) -> FastAPI:
    resolved = config or load_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = AgentServices(resolved)
        yield
        app.state.services.shutdown()

    app = FastAPI(
        title="Local Continual Learning Agent",
        version="0.1.0",
        summary="Frozen local base model, persistent memory, and versioned QLoRA adapters.",
        lifespan=lifespan,
    )
    app.state.config = resolved

    @app.exception_handler(AgentError)
    async def _agent_error(_request: Request, exc: AgentError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"error": exc.message})

    def services(request: Request) -> AgentServices:
        return request.app.state.services

    def confirm(request: Request) -> None:
        header = resolved.system.confirm_header
        if request.headers.get(header) != resolved.system.confirm_value:
            raise ConfirmationRequired(
                f"Send header {header}: {resolved.system.confirm_value} to confirm this local operation."
            )

    @app.get("/health")
    def health(request: Request) -> dict:
        return services(request).health()

    @app.get("/system/hardware")
    def hardware() -> dict:
        return probe(str(resolved.root.drive + "\\" if resolved.root.drive else resolved.root)).to_dict()

    @app.get("/model/status")
    def model_status(request: Request) -> dict:
        return services(request).runtime.status()

    @app.post("/chat/completions")
    def chat(request: Request, body: ChatRequest) -> dict:
        return services(request).chat(
            messages=[message.model_dump() for message in body.messages],
            conversation_id=body.conversation_id,
            temperature=body.temperature,
            top_p=body.top_p,
            max_tokens=body.max_tokens,
        )

    @app.post("/chat/feedback")
    def feedback(request: Request, body: FeedbackRequest) -> dict:
        return services(request).feedback(body.model_dump())

    @app.get("/memory")
    def list_memory(request: Request, category: str | None = None, status: str | None = None) -> dict:
        return {"memories": services(request).memory.list(category=category, status=status)}

    @app.post("/memory")
    def add_memory(request: Request, body: MemoryRequest) -> dict:
        return services(request).memory.add(
            category=body.category,
            content=body.content,
            source=body.source,
            confirm_replace_id=body.confirm_replace_id,
        )

    @app.delete("/memory/{memory_id}")
    def delete_memory(request: Request, memory_id: str) -> dict:
        confirm(request)
        services(request).memory.delete(memory_id)
        return {"deleted": memory_id}

    @app.get("/training/status")
    def training_status(request: Request) -> dict:
        return services(request).training_status()

    @app.post("/training/start")
    def training_start(request: Request, body: TrainingRequest) -> dict:
        confirm(request)
        return services(request).start_training(force=body.force)

    @app.post("/training/stop")
    def training_stop(request: Request) -> dict:
        confirm(request)
        return services(request).controller.request_stop()

    @app.get("/adapters")
    def list_adapters(request: Request) -> dict:
        return {"adapters": services(request).registry.list_versions()}

    @app.get("/adapters/active")
    def active_adapter(request: Request) -> dict:
        version = services(request).registry.active_version()
        metadata = None if version is None else services(request).registry.read_metadata(version)
        return {"version": version, "metadata": metadata}

    @app.post("/adapters/{version}/activate")
    def activate_adapter(request: Request, version: str) -> dict:
        confirm(request)
        if services(request).scheduler.mode == "training":
            from app.core.errors import ResourceBusy

            raise ResourceBusy("Cannot swap adapters while training is running")
        metadata = services(request).registry.activate(version, require_weights=True)
        services(request).runtime.unload()
        return {"activated": version, "metadata": metadata}

    @app.post("/adapters/rollback")
    def rollback(request: Request) -> dict:
        confirm(request)
        if services(request).scheduler.mode == "training":
            from app.core.errors import ResourceBusy

            raise ResourceBusy("Cannot roll back while training is running")
        metadata = services(request).registry.rollback()
        services(request).runtime.unload()
        return {"activated": metadata["version"], "metadata": metadata}

    return app


app = create_app()
