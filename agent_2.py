from langchain_core.prompts import PromptTemplate, ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import JsonOutputParser
import json
import re
import threading
from dotenv import load_dotenv
load_dotenv()
from docx import Document

QUOTA_EXHAUSTED_OUTPUT = "QUOTA EXHAUSTED"


def _is_quota_exhausted_error(error):
    """Return True when the exception indicates a 429/quota limit condition."""
    error_text = str(error).lower()
    return (
        "429" in error_text
        or "quota" in error_text
        or "insufficient_quota" in error_text
        or "rate limit" in error_text
        or "too many requests" in error_text
    )

_doc_lock = threading.Lock()

def write_to_doc(agent_name, output):
    doc_path = "agent_outputs.docx"
    with _doc_lock:
        try:
            doc = Document(doc_path)
        except Exception:
            doc = Document()
        doc.add_paragraph(f"{agent_name} Output: {output}")
        doc.save(doc_path)


parser = JsonOutputParser()

# Llama model for prerequisite extraction
llama_model = ChatOllama(model="llama3", temperature=0)

# OpenAI model for web search-based resource finding
openai_model = ChatOpenAI(
    model="gpt-4o-mini",           # or gpt-4.1 if you have access
    output_version="responses/v1"  # required for tool support
)

# Define the Open Web Search Tool
open_web_search_tool = {"type": "web_search"}
llm_with_search = openai_model.bind_tools([open_web_search_tool])
def recommend_for_topics(subject, topics):
    """Given a list of topic strings, return a dict: topic -> list of resources."""
    topics_json = json.dumps(topics)
    template_1 = PromptTemplate(
        template=(
            "You are an expert in {subject}. "
            "Given the following JSON list of topics: {topics_json}, "
            "return ONLY a valid JSON object where each key is a topic "
            "and its value is a list of prerequisite concepts required to learn it. "
            "Do not include any explanations, just return the JSON.\n"
            "{format_instructions}"
        ),
        input_variables=["subject", "topics_json"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )
    # We call this partial variable, kyunki ye runtime par fill nahi hora, runtime se pehle hi fill ho jaata hai

    # Use Llama for prerequisite extraction
    chain = template_1 | llama_model
    response = chain.invoke({'subject':subject ,'topics_json': topics_json})
    
    # Try to parse JSON from the response, handling extra text
    json_match = re.search(r'\{.*\}', response.content, re.DOTALL)
    if json_match:
        try:
            intermediate_result = json.loads(json_match.group())
        except json.JSONDecodeError:
            intermediate_result = {}
    else:
        intermediate_result = {}
                                        
    template_2 = PromptTemplate(
        template=(
            "You are an expert in {subject}. "
            "Given the following JSON object {intermediate_json}, where each key is a topic "
            "and each value is a list of prerequisites, use the web search tool to find learning resources "
            "(articles, tutorials, or videos) for each prerequisite. "
            "Return a JSON object where each key is a topic and its value is another dict "
            "mapping each prerequisite to a resource link.\n"
            "{format_instructions}"
        ),
        input_variables=["subject", "intermediate_json"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )
    
    # Use OpenAI with web search for resource finding
    chain_2 = template_2 | llm_with_search | parser
    try:
        result = chain_2.invoke({'subject':subject ,'intermediate_json': intermediate_result})
    except Exception as error:
        if _is_quota_exhausted_error(error):
            result = QUOTA_EXHAUSTED_OUTPUT
        else:
            raise
        
    write_to_doc("Agent_2", result)
    print("Agent2_Output", result)
    return result

# Test the function
if __name__ == "__main__":
    test_result = recommend_for_topics('Machine Learning', ["PCA", "Linear Regression", "Logistic Regression"])
    print("Test completed successfully!")