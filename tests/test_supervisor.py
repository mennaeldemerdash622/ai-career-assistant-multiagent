import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage

from agents.supervisor import build_career_graph


ALL = [
    "job_matching_agent",
    "cv_analyst_agent",
    "cover_letter_agent",
    "interview_preparation_agent",
]


class ToolCapableFakeChatModel(GenericFakeChatModel):
    """Offline test model that accepts tool binding without using it."""

    def bind_tools(self, tools, **kwargs):
        return self


def make_llm(*messages):
    return ToolCapableFakeChatModel(messages=iter(messages))


@pytest.mark.parametrize(
    ("allowed", "mode"),
    [
        (["cv_analyst_agent"], "last_message"),
        (
            ["cv_analyst_agent", "cover_letter_agent"],
            "last_message",
        ),
        (
            [
                "cv_analyst_agent",
                "cover_letter_agent",
                "interview_preparation_agent",
            ],
            "last_message",
        ),
        (ALL, "last_message"),
        (["cover_letter_agent"], "full_history"),
    ],
)
def test_graph_contains_only_allowed_workers(allowed, mode):
    graph = build_career_graph(
        make_llm(),
        allowed,
        output_mode=mode,
    )

    assert set(graph.get_graph().nodes) == {
        "__start__",
        "__end__",
        "career_supervisor",
        *allowed,
    }


@pytest.mark.parametrize(
    "allowed",
    [
        [],
        ["unknown_agent"],
        ["cv_analyst_agent", "cv_analyst_agent"],
    ],
    ids=["empty", "unknown", "duplicate"],
)
def test_invalid_worker_lists_are_rejected(allowed):
    with pytest.raises(ValueError):
        build_career_graph(make_llm(), allowed)


def test_offline_handoff_round_trip():
    handoff = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "transfer_to_cv_analyst_agent",
                "args": {},
                "id": "call_1",
            }
        ],
    )

    llm = make_llm(
        handoff,
        AIMessage(content="CV reviewed."),
        AIMessage(content="All tasks done."),
    )

    graph = build_career_graph(
        llm,
        ["cv_analyst_agent", "cover_letter_agent"],
    )

    messages = graph.invoke(
        {
            "messages": [
                ("user", "Review this example profile.")
            ]
        }
    )["messages"]

    tool_names = [
        message.name
        for message in messages
        if isinstance(message, ToolMessage)
    ]

    assert tool_names == [
        "transfer_to_cv_analyst_agent",
        "transfer_back_to_career_supervisor",
    ]

    speakers = {
        message.name
        for message in messages
        if isinstance(message, AIMessage)
    }

    assert speakers == {
        "career_supervisor",
        "cv_analyst_agent",
    }

    assert messages[-1].content == "All tasks done."
