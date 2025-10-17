import os, json, streamlit as st
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings
from smart_prompts import SMART_SYSTEM_PROMPT, EVALUATE_PROMPT, UPGRADE_TASK_PROMPT

st.set_page_config(page_title="SMART Evaluator", page_icon="✨", layout="wide", initial_sidebar_state="collapsed")

# Dark mode gold/navy theme
st.markdown("""
    <style>
        body { background-color: #0b132b; color: #f0f0f0; }
        .stButton>button {
            background-color: #e3b23c;
            color: #0b132b;
            font-weight: bold;
            border-radius: 10px;
            border: none;
        }
        .stButton>button:hover {
            background-color: #ffcc00;
            color: black;
        }
    </style>
""", unsafe_allow_html=True)

st.title("SMART Evaluator™")
st.write("**Powered by the SMART Skills™ Framework for Cognitive Excellence.**")
st.write("*“Breaking free from compliance-based models — one lesson at a time.”*")

st.divider()

PERSIST_DIR = os.getenv("PERSIST_DIR", "./vectordb")

def get_embeddings():
    if os.getenv("USE_OPENAI_EMBEDDINGS", "false").lower() in ("1","true","yes"):
        return OpenAIEmbeddings()
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def get_retriever(k=4):
    embeddings = get_embeddings()
    vect = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)
    return vect.as_retriever(search_kwargs={"k": k})

def call_openai(prompt, system, temp=0.2):
    from openai import OpenAI
    client = OpenAI()
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role":"system","content":system},{"role":"user","content":prompt}],
        temperature=temp,
        response_format={"type":"json_object"}
    )
    return resp.choices[0].message.content

def ensure_json(txt):
    try:
        return json.loads(txt)
    except Exception:
        return {"raw_output": txt}

schema = {
    "overall_rating": "Innovator|Trailblazer|Explorer|Apprentice",
    "evidence": ["..."],
    "growth_steps": ["..."],
    "student_task_upgrade": "...",
    "citations": ["source..."]
}
schema_str = json.dumps(schema, indent=2)

tab1, tab2 = st.tabs(["Evaluate", "Upgrade Task"])

with tab1:
    st.subheader("Evaluate with SMART Skills™")
    lesson = st.text_area("Paste a lesson or observation:", height=200)
    if st.button("Run Evaluation", type="primary"):
        retriever = get_retriever()
        chunks = retriever.get_relevant_documents(lesson)
        context = "\n\n".join([c.page_content for c in chunks])
        system = SMART_SYSTEM_PROMPT.format(schema=schema_str)
        prompt = EVALUATE_PROMPT.format(context=context, input=lesson)
        out = call_openai(prompt, system)
        st.json(ensure_json(out))

    if st.button("Try a Sample Evaluation"):
        sample = "Students design a community solution addressing climate change using AI tools and local data."
        retriever = get_retriever()
        chunks = retriever.get_relevant_documents(sample)
        context = "\n\n".join([c.page_content for c in chunks])
        system = SMART_SYSTEM_PROMPT.format(schema=schema_str)
        prompt = EVALUATE_PROMPT.format(context=context, input=sample)
        out = call_openai(prompt, system)
        st.json(ensure_json(out))

with tab2:
    st.subheader("Upgrade a Student Task")
    task = st.text_area("Paste a student task to improve:", height=150)
    if st.button("Upgrade Task"):
        retriever = get_retriever()
        chunks = retriever.get_relevant_documents(task)
        context = "\n\n".join([c.page_content for c in chunks])
        system = "You are SMART Evaluator. Return valid JSON only."
        prompt = UPGRADE_TASK_PROMPT.format(context=context, input=task)
        out = call_openai(prompt, system)
        st.json(ensure_json(out))

st.divider()
st.markdown("© 2025 SMART Systems™ – All rights reserved")