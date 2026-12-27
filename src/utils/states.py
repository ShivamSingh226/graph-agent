from typing_extensions import Annotated, TypedDict, NotRequired
from typing import Optional, List

from src.utils.objects import Analyst
from langgraph.graph import MessagesState
import operator

class GenerateAnalystsState(TypedDict):
    topic: str # Research topic
    max_analysts: int # Maximum number of analysts to generate
    human_analyst_feedback: NotRequired[Optional[str]] # Feedback from a human analyst, if available
    analysts: NotRequired[List[Analyst]] # List of all our analysts, if available



class InterviewState(MessagesState):
    max_num_turns: int # Maximum number of turns in the interview
    context: Annotated[list, operator.add] # source of docs
    analyst: Analyst # my analyst
    interview: str # interview transcript
    sections: list # final key we duplicate in outer state for send() api


class ResearchGraphState(TypedDict):
    topic: str # Research topic
    max_analysts: int # Number of analysts
    human_analyst_feedback: NotRequired[Optional[str]] # Human feedback
    analysts: List[Analyst] # Analyst asking questions
    sections: Annotated[list, operator.add] # Send() API key
    introduction: str # Introduction for the final report
    content: str # Content for the final report
    conclusion: str # Conclusion for the final report
    final_report: str # Final report