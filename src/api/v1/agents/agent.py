
import os
from typing import TypedDict, List


import cohere
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END


from src.api.v1.schemas.query_schema import AIResponse
from src.core.db import get_vector_store


load_dotenv(override=True)




# ── 1. State ───────────────────────────────────────────────────────────────────
# The state is the shared data that flows through the entire graph.
# Each node reads from state and returns updated state.


class RAGState(TypedDict):
   query: str
   retrieved_docs: List[Document]   # Output of Node 1 — wide retrieval (k=10)
   reranked_docs: List[Document]    # Output of Node 2 — narrowed by reranker (top_n=3)
   response: dict                   # Output of Node 3 — final structured answer
   retries: int


def guardrail_node(state: RAGState) -> RAGState:
    llm = ChatGoogleGenerativeAI(
        model=os.getenv("GOOGLE_LLM_MODEL"),
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )

    prompt = ChatPromptTemplate([
        ("system", "You are a helpful HR assistant. You classify whether a user's query"
        "can be answered using an internal company knowledge base."
        "If it is unrelated, chit-chat, personal, or external knowledge, return 'out_of_scope'."
        "Otherwise return 'in_scope'. Only return one word.") ,
        ("human", "{query}")
    ])

    result = (prompt | llm).invoke({"query": state["query"]})

    label = result.content.strip().lower() 

    if label == "out_of_scope":
        return {
            **state,
            "response": "out_of_scope"
        }
    return {
        **state,
        "response": "in_scope"
    }

def guardrail_route(state: RAGState) -> str:
    return state["response"]


# ── 2. Node: Vector Search ───────────────────────────────────────────────────
# Uses a bi-encoder (Google Gemini embeddings) to find semantically similar chunks.
# We retrieve k=10 to cast a wide net — the reranker will narrow this down.


def vector_search_node(state: RAGState) -> RAGState:
   vector_store = get_vector_store()
   docs = vector_store.similarity_search(state["query"], k=20)
   print(f"[vector_search_node] Retrieved {len(docs)} chunks from PGVector")
   return {**state, "retrieved_docs": docs}



# Uses Cohere's cross-encoder reranker.
# Unlike bi-encoders (which embed query and doc separately),
# a cross-encoder sees query + doc TOGETHER → more accurate relevance scoring.


def rerank_node(state: RAGState) -> RAGState:
   co = cohere.ClientV2(api_key=os.getenv("COHERE_API_KEY"))
   docs = state["retrieved_docs"]


   rerank_response = co.rerank(
       model="rerank-english-v3.0",
       query=state["query"],
       documents=[doc.page_content for doc in docs],
       top_n=10
   )


   # Map Cohere result indices back to LangChain Document objects
   reranked_docs = [docs[r.index] for r in rerank_response.results]


   print(f"[rerank_node] Top {len(reranked_docs)} chunks after reranking:")
   for i, r in enumerate(rerank_response.results):
       print(f"  Rank {i+1} | Cohere score: {r.relevance_score:.4f} | original index: {r.index}")


   return {**state, "reranked_docs": reranked_docs}



def rewrite_query_node(state: RAGState) -> RAGState:
    llm = ChatGoogleGenerativeAI(
        model=os.getenv("GOOGLE_LLM_MODEL"),
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Rewrite the user's query in one concise sentence to improve document retrieval."),
        ("human", "{query}")
    ])

    # Invoke the LLM to check relevance
    chain = prompt | llm
    rewritten = chain.invoke({"query": state["query"]})

    return {
        **state,
        "query": rewritten.content,
        "retries": state["retries"]+1
    }

# The decision node evaluates whether the retrieved chunks are relevant. If not,
# it will rephrase the query and send it back to the vector search node.
# If the chunks are relevant, it moves to the answer generation node.

def decision_node(state: RAGState) -> RAGState:
    llm = ChatGoogleGenerativeAI(
        model=os.getenv("GOOGLE_LLM_MODEL"),
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )

    # Check relevance of retrieved chunks by sending them to the LLM
    context = "\n\n".join([doc.page_content for doc in state["reranked_docs"]])
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an AI assistant that evaluates document relevance. "
                   "Please return 'relevant' if the documents are relevant to the user's query, "
                   "otherwise return 'not relevant'. Only return the word 'relevant' or 'not relevant'."),
        ("human", f"Question: {state['query']}\nContext: {context}")
    ])

    # Invoke the LLM to check relevance
    chain = prompt | llm
    response = chain.invoke({"query": state["query"], "context": context})
    print(f"LLM response: {response}")

    # If the response indicates relevance, proceed to generate answer node
    if response.content == 'relevant':
        print("[decision_node] Documents are relevant. Proceeding to answer generation.")
        return {**state, "response": "relevant"}  # Continue to next node

    # If the response indicates the documents are not relevant, rephrase the query
    if response.content == 'not relevant':
        if state["retries"] < 3:  # Check if we have retry attempts left
            print(f"[decision_node] Documents are not relevant. Rephrasing query and retrying. Retry count: {state['retries']}")
            return {**state, "response": "retry"}  # Loop back to retrieval node
        return {**state, "response": "failed"}


# ── 4. Node 3: Generate Answer ─────────────────────────────────────────────────
# Formats the top 3 reranked chunks as context and calls Gemini LLM.
# Uses structured output to enforce the AIResponse schema.


def generate_answer_node(state: RAGState) -> RAGState:
   llm = ChatGoogleGenerativeAI(
       model=os.getenv("GOOGLE_LLM_MODEL"),
       google_api_key=os.getenv("GOOGLE_API_KEY")
   )
   structured_llm = llm.with_structured_output(AIResponse)


   context = "\n\n".join([
       f"[Source: {doc.metadata.get('source', 'unknown')} | Page: {doc.metadata.get('page', '?')}]\n{doc.page_content}"
       for doc in state["reranked_docs"]
   ])


   prompt = ChatPromptTemplate.from_messages([
       (
           "system",
           "You are a helpful assistant. Answer the user's question using only the "
           "provided context. Be precise and always cite the source document and page number. If the provided context is empty due to irrelevant query, politely deny the user's query."
           "If the provided context is empty, politely inform that you could not get the information from the content in few different words."
       ),
       ("human", "Context:\n{context}\n\nQuestion: {query}")
   ])


   chain = prompt | structured_llm
   result = chain.invoke({"context": context, "query": state["query"]})


   print(f"[generate_answer_node] Answer generated.")
   return {**state, "response": result.model_dump()}

def route(state: RAGState) -> str:
    return state["response"]

# ── 5. Build the LangGraph ─────────────────────────────────────────────────────
# Three nodes wired in a simple linear sequence.
#   vector_search → rerank → generate_answer → END


def build_rag_graph():
   graph = StateGraph(RAGState)

   graph.add_node("guardrail", guardrail_node)
   graph.add_node("vector_search", vector_search_node)
   graph.add_node("rerank", rerank_node)
   graph.add_node("decision", decision_node)
   graph.add_node("generate_answer", generate_answer_node)
   graph.add_node("rewrite", rewrite_query_node)


   graph.set_entry_point("guardrail")

   graph.add_conditional_edges(
       "guardrail",
       guardrail_route,
       {
           "in_scope": "vector_search",
           "out_of_scope": "generate_answer"
       }
   )

   graph.add_edge("vector_search", "rerank")
   graph.add_edge("rerank", "decision")

   graph.add_conditional_edges(
       "decision",
       route,
       {
           "relevant": "generate_answer",
           "retry": "rewrite",
           "failed": "generate_answer"
       }
   )
   graph.add_edge("rewrite", "vector_search")
   graph.add_edge("generate_answer", END)


   return graph.compile()


# Compile once at module load — reused across all requests
rag_graph = build_rag_graph()


# ── 6. Public entrypoint (called by query_service.py) ─────────────────────────
def run_vector_search_agent(query: str) -> dict:
   initial_state: RAGState = {
       "query": query,
       "retrieved_docs": [],
       "reranked_docs": [],
       "response": {},
       "retries": 0
   }
   final_state = rag_graph.invoke(initial_state)
   return final_state["response"]