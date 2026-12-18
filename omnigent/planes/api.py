"""Requests and replies shared by the plane interfaces."""

from datetime import date
from typing import Any, Literal, Protocol

from pydantic import AliasChoices, AliasPath, BaseModel, ConfigDict, Field, field_serializer

from omnigent.errors import ErrorCode, OmnigentError
from omnigent.stores.conversation_store import DeliveryClaim

PLANE_API_VERSION = "1.2"
PLANE_API_HEADER = "X-Omnigent-Plane-Api"
PLANE_TOKEN_HEADER = "X-Omnigent-Plane-Token"
ROLE_SESSION_PATH = "/internal/v1/role-sessions"
DELEGATED_ROLE_SESSION_PATH = ROLE_SESSION_PATH + "/delegated"
ROLE_DELEGATION_HEADER = "X-Omnigent-Role-Delegation"


class PlaneError(BaseModel):
    """A stable error body without session data or credentials."""

    code: str
    message: str
    retry_after: int | None = None


class TurnDeliveryRequest(BaseModel):
    """A turn authored by a project's user, for the session plane to accept."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    workspace_id: int
    project_id: str
    stable_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    text: str
    user_id: str | None
    automatic: str | None = None
    label_keys: tuple[str, ...] | None = None
    delivery_claim: DeliveryClaim | None = None


class TurnDeliveryReply(BaseModel):
    """The successful reply shared with the later transport implementation."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    result: Literal["delivering", "saved"]


class WithdrawForwardsRequest(BaseModel):
    """Drop a session's queued forwards that came through one removed Slack link."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    workspace_id: int
    project_id: str
    session_id: str
    binding_id: str = Field(pattern=r"^[0-9a-f]{32}$")


class WithdrawForwardsReply(BaseModel):
    """How many queued forwards the session plane dropped."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    dropped: int = Field(ge=0)


class TurnDelivery(Protocol):
    """Accept a turn without exposing session storage to its caller."""

    async def deliver(self, session_id: str, request: TurnDeliveryRequest) -> bool | None:
        """Return True for delivered or saved, False to drop, or None to retry later."""
        ...

    async def withdraw_forwards(
        self, session_id: str, workspace_id: int, project_id: str, binding_id: str
    ) -> int:
        """Drop the session's unclaimed forwards through a removed link; how many.

        A session plane that predates this request drops nothing, which is logged.
        """
        ...


class TurnEndedEvent(BaseModel):
    """A completed turn, retaining its observed transcript boundary."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    kind: Literal["turn_ended"] = "turn_ended"
    session_id: str
    owner_id: str | None
    owner_generation: str | None = None
    status: str
    at: int
    boundary: int | None = None
    session_created_at: int | None = None


class CostEvent(BaseModel):
    """An approximate cost increment, dated and rounded by the session plane."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    kind: Literal["cost"] = "cost"
    session_id: str
    root_session_id: str
    owner_id: str | None
    owner_generation: str | None = None
    day: date
    micro_usd: int


SessionEvent = TurnEndedEvent | CostEvent


class SessionEventsRequest(BaseModel):
    """One bounded batch for a project in one workspace."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    workspace_id: int
    events: list[SessionEvent] = Field(max_length=50)


class SessionEvents(Protocol):
    """Deliver disposable hints; saved project state supplies eventual recovery."""

    def ready(self) -> bool:
        """Whether this receiver has advertised support for session events."""
        ...

    async def probe(self, project_id: str) -> None:
        """Refresh receiver capabilities without applying events."""
        ...

    async def send(self, project_id: str, request: SessionEventsRequest) -> None:
        """Accept a batch, or raise if the batch was lost."""
        ...


class SessionEventsUnsupported(RuntimeError):
    """The receiver definitively cannot apply this batch; local dispatch is safe."""


class RoleSessionAuthority(BaseModel):
    """The account generation captured when the caller authenticated."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    user_id: str
    generation: str | None

    @classmethod
    def capture(cls) -> "RoleSessionAuthority | None":
        from omnigent.db.account_authority import account_generation, current_account_user

        user_id = current_account_user()
        return cls(user_id=user_id, generation=account_generation(user_id)) if user_id else None


class RoleSessionRequest(BaseModel):
    """A role start whose settings and retry key the project plane selected."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    workspace_id: int
    project_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    identity_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    start_key: str = Field(min_length=1, max_length=512)
    user_id: str | None
    title: str
    fields: dict[str, Any] = Field(default_factory=dict)
    # Keep provenance outside the session create fields on the internal wire.
    inherits_project_mode: bool | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "inherits_project_mode", AliasPath("fields", "inherits_project_mode")
        ),
        exclude_if=lambda value: value is None,
    )
    resolved_harness: str | None = Field(default=None, exclude=True)
    identity_source: str | None = None
    stopped_session_id: str | None = None
    authority: RoleSessionAuthority | None = None
    client_surface: str | None = Field(
        default=None, pattern=r"^(web|desktop|ios|android|mobile|cli|unknown)$"
    )
    browser_agent_tools: str | None = Field(default=None, pattern=r"^(on|trusted)$")
    caller_slice_keyed: bool = False
    started_by: str | None = None
    starter_authority: RoleSessionAuthority | None = None

    def validate_remote_permissions(self) -> None:
        """Refuse ambiguous project modes before sending to a string-only receiver."""
        from omnigent.factory.session_overlay import project_mode_harness, validate_project_mode

        mode = self.fields.get("permission_mode")
        if mode is None or not self.inherits_project_mode:
            return
        harness = project_mode_harness(
            {
                "harness": self.resolved_harness or self.fields.get("harness_override"),
                "agent_id": self.fields.get("agent_id"),
            },
            {},
        )
        if not harness and mode == "default":
            raise OmnigentError(
                "Manual is unavailable until the role's harness is known. "
                "Choose Claude Code or set a compatible role permission mode.",
                code=ErrorCode.INVALID_INPUT,
            )
        validate_project_mode(harness, mode)

    @field_serializer("fields")
    def _encode_project_mode(self, fields: dict[str, Any]) -> dict[str, Any]:
        encoded = dict(fields)
        encoded.pop("inherits_project_mode", None)
        if encoded.get("permission_mode") is None:
            encoded.pop("permission_mode", None)
        return encoded


class RoleSessionReply(BaseModel):
    """The ready session created or found by a role-start request."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    session_id: str
    joined: bool


class RoleSessions(Protocol):
    """Create a session without exposing session writes to the project plane."""

    async def create(self, request: RoleSessionRequest) -> RoleSessionReply: ...

    async def discard(self, session_id: str) -> None:
        """Archive a losing role session without removing its work, when supported."""
        ...
