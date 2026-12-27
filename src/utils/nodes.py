from dotenv import load_dotenv
load_dotenv()
from src.utils.states import GenerateAnalystsState, InterviewState, ResearchGraphState
from src.utils.models import llm
from src.utils.prompts import analyst_instructions, answer_instructions, question_instructions, search_instructions, section_writer_instructions, report_writer_instructions, intro_conclusion_instructions
from src.utils.objects import Analyst, Perspectives, SearchQuery
from langchain.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt
from langchain_tavily import TavilySearch
from langchain_core.messages import get_buffer_string
# nodes

def create_analysts(state: GenerateAnalystsState): 
    """Create analysts based on the given state.

    Args:
        state (GenerateAnalystsState): The state containing information for generating analysts.

    Returns:
        None
    """
    topic = state["topic"]
    max_analysts = state["max_analysts"]
    if isinstance(max_analysts, bool) or not isinstance(max_analysts, int) or max_analysts < 0:
        raise ValueError("max_analysts must be a non-negative integer")
    human_analyst_feedback = state.get("human_analyst_feedback","")


    structured_llm = llm.with_structured_output(Perspectives)


    system_message= analyst_instructions.format(topic=topic,  human_analyst_feedback=human_analyst_feedback, max_analysts=max_analysts)


    # Generate questions

    analysts = structured_llm.invoke([SystemMessage(content=system_message)]+[HumanMessage(content="Please generate a set of analysts.")])
    if not isinstance(analysts, Perspectives):
        raise TypeError("Expected a Perspectives object")

    return {"analysts": analysts.analysts}


def human_feedback(state: GenerateAnalystsState):
    """This is where human gives feedback about analysts"""
    feedback=interrupt({
        "question":"Are these analysts satisfactory?",
        "analysts":[
            analyst.model_dump() if hasattr(analyst, "model_dump") else analyst  # models.dump() part of pydantic
            for analyst in state.get("analysts", [])
        ],
        "instructions": "Return feedback to regenerate analysts "
        "or return empty/perfect/continue/okay to approve and continue the graph"
    
    })

    if feedback is None:
        return {"human_analyst_feedback": None}
    if isinstance(feedback, str):
        feedback=feedback.strip()

        if feedback == "":
            return {"human_analyst_feedback": None}

        if feedback.lower() in ["perfect","okay", "continue","yes"]:
            return {"human_analyst_feedback": None}

        return {"human_analyst_feedback": feedback}

    return {"human_analyst_feedback": None}



def generate_question(state: InterviewState):
    """Generate a question based on the interview state."""
    # Implementation goes here
    analyst = state["analyst"]
    if isinstance(analyst, dict):
        analyst=Analyst.model_validate(analyst)

    messages=state["messages"]

    # Generate a question based on the current interview state and messages
    system_message=question_instructions.format(goals=analyst.persona)
    question = llm.invoke([SystemMessage(content=system_message)]+messages)

    return {"messages":[question]}

def search_web(state: InterviewState):
    """Search the web based on the interview state."""
    # Implementation goes here
    structured_llm=llm.with_structured_output(SearchQuery)

    search_instruction_system_message=SystemMessage(content=search_instructions)
    tavily_search=TavilySearch(max_results=3)
    search_query=structured_llm.invoke([search_instruction_system_message]+state["messages"])

    # search now
    data=tavily_search.invoke({"query":search_query.query})
    search_docs=data.get("results",data)


    formatted_search_docs="\n\n---\n\n".join(
        [
            f'<Document href="{doc["url"]}">\n{doc["content"]}\n</Document>'
            for doc in search_docs
        ]
    )
    return {"context":[formatted_search_docs]}



def search_web2(state: InterviewState):
    """Search the web based on the interview state."""
    # Implementation goes here
    structured_llm=llm.with_structured_output(SearchQuery)

    search_instruction_system_message=SystemMessage(content=search_instructions)
    tavily_search=TavilySearch(max_results=3)
    search_query=structured_llm.invoke([search_instruction_system_message]+state["messages"])

    # search now
    data=tavily_search.invoke({"query":search_query.query})
    search_docs=data.get("results",data)


    formatted_search_docs="\n\n---\n\n".join(
        [
            f'<Document href="{doc["url"]}">\n{doc["content"]}\n</Document>'
            for doc in search_docs
        ]
    )
    return {"context":[formatted_search_docs]}


def generate_answer(state: InterviewState):
    """Node to answer a question"""


    # get state

    analyst=state["analyst"]
    messages=state["messages"]
    context=state.get("context",[])

    if isinstance(analyst, dict):
        analyst=Analyst.model_validate(analyst)

    system_message=answer_instructions.format(goals=analyst.persona,context=context)
    answer = llm.invoke([SystemMessage(content=system_message)]+messages)
    
    # name the message as coming from expert
    answer.name="expert"
    return {"messages":[answer]}

def save_interview(state: InterviewState):
    """Save the interview state to a persistent storage."""
    # Implementation goes here
    messages = state["messages"]

    interview = get_buffer_string(messages)
     
    # Here you would save `interview_data` to a database or file
    return {"interview": interview}

def write_section(state: InterviewState):
    """Node to answer a question"""

    interview=state["interview"]
    context=state["context"]
    analyst=state["analyst"]

    if isinstance(analyst, dict):
        analyst=Analyst.model_validate(analyst)

    system_message=section_writer_instructions.format(focus=analyst.description)
    section=llm.invoke([SystemMessage(content=system_message)]+
                       [HumanMessage(content=f"Use this source to write your section: {context}")])

    return {"sections":[section.content]}


def write_report(state: ResearchGraphState):
    sections=state["sections"]
    topic=state["topic"]

    formatted_str_sections="\n\n".join([f"{section}" for section in sections])

    system_message=report_writer_instructions.format(topic=topic,context=formatted_str_sections)
    report=llm.invoke([SystemMessage(content=system_message)]+[HumanMessage(content=f"Use these sections to write the report based upon the memos:")])
    return {"content": report.content}


def write_introduction(state: ResearchGraphState):

    # Full set of sections
    sections=state["sections"]
    topic=state["topic"]

    formatted_str_sections="\n\n".join([f"{section}" for section in sections])

    instructions=intro_conclusion_instructions.format(topic=topic,formatted_str_sections=formatted_str_sections)
    introduction=llm.invoke([SystemMessage(content=instructions)]+[HumanMessage(content=f"Use these sections to write the introduction:")])
    return {"introduction": introduction.content}

def write_conclusion(state: ResearchGraphState):

    # Full set of sections
    sections=state["sections"]
    topic=state["topic"]

    formatted_str_sections="\n\n".join([f"{section}" for section in sections])

    instructions=intro_conclusion_instructions.format(topic=topic,formatted_str_sections=formatted_str_sections)
    conclusion=llm.invoke([SystemMessage(content=instructions)]+[HumanMessage(content=f"Use these sections to write the conclusion:")])
    return {"conclusion": conclusion.content}


def finalize_report(state: ResearchGraphState):
    """This is the "reduce" step where the final report is compiled from all sections."""


    content=state["content"]
    if content.startswith("## Insights"):
        content=content.removeprefix("## Insights").strip()
    if "## Sources" in content:
        try:
            content,sources=content.split("\n## Sources\n")
            content=content.rstrip()
        except:
            sources=None
    else:
        sources=None

    final_report=state["introduction"]+"\n\n---\n\n"+content+"\n\n---\n\n"+state["conclusion"]
    if sources is not None:
        final_report+="\n\n## Sources\n"+sources

    return {"final_report": final_report}