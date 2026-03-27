from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import JsonOutputParser
import json
import threading
from dotenv import load_dotenv
from docx import Document

load_dotenv()

# Initialize model and parser
model = ChatOllama(model="llama3", temperature=0)
parser = JsonOutputParser()

format_instructions = parser.get_format_instructions()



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



def extract_topics_from_text(subject: str, text: str, max_tokens: int = 512):
    # Stateless chat history for each call

    SYSTEM_PROMPT = (
    "You are an expert content summarizer. Your task is to analyze chunks of transcripts "
    "from a video lecture of the subject - {subject} and extract only the names of the core topics taught. Drop the topics not related to {subject}\n"
    "{format_instructions}").format(subject=subject, format_instructions=format_instructions)
    chat_history = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=text)
    ]
    
    result = model.invoke(chat_history)
    
    # Safe JSON parsing
    try:
        structured_result = parser.parse(result.content)
    except Exception:
        try:
            structured_result = json.loads(result.content)
        except Exception:
            structured_result = []
    
    print("Agent1_Output:", structured_result)
    write_to_doc("Agent_1", structured_result)
    return structured_result



