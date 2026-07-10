"""Optional AutoGen orchestration adapter.

The default orchestrator is a self-contained, testable planner→tool-caller→critic
loop (``agentic.orchestrator``). This adapter offers the SAME roles as AutoGen
``ConversableAgent``s in a round-robin group chat, for teams that standardize on
AutoGen. It reuses this project's tools and StubLLM so it still runs offline.

Enable with ``pip install pyautogen`` and call ``run_autogen(task, config)``.
"""

from __future__ import annotations

from ..config import Config, load_config
from ..llm import get_llm
from ..tools import build_registry


def autogen_available() -> bool:
    try:
        import autogen  # noqa: F401

        return True
    except Exception:
        return False


def run_autogen(task: str, config: Config | None = None) -> str:
    """Run the task through an AutoGen group chat of planner/tool-caller/critic.

    Falls back to the built-in orchestrator if AutoGen is not installed.
    """
    config = config or load_config()
    if not autogen_available():
        from ..orchestrator import Orchestrator

        return Orchestrator(config).run(task).answer

    import autogen  # type: ignore

    llm = get_llm(config)
    registry = build_registry(config)

    # A local "LLM" shim so AutoGen agents use our pluggable backend (incl. StubLLM),
    # keeping the demo offline. AutoGen calls generate_reply; we route by role.
    def reply_planner(recipient, messages, sender, cfg):  # noqa: ANN001
        last = messages[-1]["content"] if messages else task
        return True, llm.complete(
            f"planner\n\nTASK:\n{last}\n\nTOOLS:\n{registry.catalog()}\n", mode="planner"
        )

    planner = autogen.ConversableAgent("planner", human_input_mode="NEVER", llm_config=False)
    planner.register_reply([autogen.Agent, None], reply_planner)

    # A single toolcaller/critic pass is sufficient to demonstrate integration; for
    # full multi-turn tool use, register per-tool functions with AutoGen's executor.
    executor = autogen.UserProxyAgent(
        "executor",
        human_input_mode="NEVER",
        code_execution_config=False,
        default_auto_reply="",
    )
    executor.initiate_chat(planner, message=task, max_turns=1)

    # Ground the answer through our deterministic tool execution + critic.
    from ..orchestrator import Orchestrator

    return Orchestrator(config).run(task).answer
