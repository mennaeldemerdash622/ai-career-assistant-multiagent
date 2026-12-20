from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.graph.state import CompiledStateGraph

from agents.tools import calculate_skill_match
from agents.workers import create_workers


def test_create_workers_returns_expected_workers():
    workers = create_workers(GenericFakeChatModel(messages=iter(())))

    assert isinstance(workers, list)
    assert all(isinstance(worker, CompiledStateGraph) for worker in workers)
    assert [worker.name for worker in workers] == [
        "job_matching_agent",
        "cv_analyst_agent",
        "cover_letter_agent",
        "interview_preparation_agent",
    ]


def test_workers_have_expected_tool_assignments():
    matching_worker, *tool_free_workers = create_workers(
        GenericFakeChatModel(messages=iter(()))
    )

    assert "tools" in matching_worker.get_graph().nodes
    assert all("tools" not in worker.get_graph().nodes for worker in tool_free_workers)
    # Exact tool registration uses the undocumented ToolNode registry.
    tool_node = matching_worker.nodes["tools"].bound
    assert tool_node.tools_by_name == {"calculate_skill_match": calculate_skill_match}


def test_cv_analyst_worker_can_be_invoked_offline():
    response = AIMessage(content="The profile provides evidence of Python experience.")
    workers = create_workers(GenericFakeChatModel(messages=iter([response])))
    analyst = next(worker for worker in workers if worker.name == "cv_analyst_agent")

    result = analyst.invoke(
        {"messages": [{"role": "user", "content": "Review this example profile."}]}
    )

    assert isinstance(result["messages"][-1], AIMessage)
    assert result["messages"][-1].content == response.content
