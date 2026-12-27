from dotenv import load_dotenv

from typing import Literal

from langchain.messages import AIMessage, HumanMessage
from langgraph.types import Send
from langgraph.graph import END  

from src.utils.states import GenerateAnalystsState, InterviewState, ResearchGraphState

load_dotenv()


# conditional edges
def should_continue(state: GenerateAnalystsState) -> Literal["create_analysts", END]:
    """return the next node to execute"""

    human_analyst_feedback = state.get("human_analyst_feedback",None)

    if human_analyst_feedback:
        return "create_analysts"
    return END

def route_messages(state: InterviewState,name:str="expert"):
    """Route between question and answer"""



    # Get messages
    messages=state["messages"]
    max_num_turns=state.get("max_num_turns", 2)

    # check the number of expert answers
    num_response=len([msg for msg in messages if isinstance(msg, AIMessage) and msg.name==name])

    if num_response >= max_num_turns:
        return "save_interview"

    return "ask_question"


def initiate_all_interviews(state: ResearchGraphState):

    """This is the map step where we run each interview in sub graph using Send API"""

    human_analyst_feedback = state.get("human_analyst_feedback", None)

    if human_analyst_feedback:
        return "create_analysts"
    else:
        topic=state["topic"]
        return [
            Send("conduct_interview",{
                "analyst":analyst,
                "messages": [
                    HumanMessage(content=f"so you said you were writing article on the topic: {topic}")
                ]
            }) for analyst in state["analysts"]
        ]
