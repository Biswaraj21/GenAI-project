import os
import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder
import numpy as np

print("Loading data...")

docs = []

def safe_str(v):
    return str(v) if pd.notna(v) else "Unknown"

# ==========================
# 1️⃣ MATCH SUMMARY DATA
# ==========================

match_df = pd.read_csv("Match Summary.csv")

for _, row in match_df.iterrows():
    content = f"""
    MATCH SUMMARY
    Match Number: {safe_str(row['Match No.'])}
    Date: {safe_str(row['Match Date'])}
    Venue: {safe_str(row['Venue'])}
    Teams: {safe_str(row['1st Team'])} vs {safe_str(row['2nd Team'])}
    Winner: {safe_str(row['Winners'])}
    Winning Margin: {safe_str(row['Winning Margin'])} {safe_str(row['Won by'])}
    Top Scorer: {safe_str(row['Top Scorer'])}
    Best Bowler: {safe_str(row['Best Bowler'])}
    Player of the Match: {safe_str(row['Player Of The Match'])}
    """

    docs.append(Document(page_content=content.strip()))


# ==========================
# 2️⃣ BATTING SUMMARY DATA
# ==========================

batting_df = pd.read_csv("Batting summaries for every match.csv")

for _, row in batting_df.iterrows():
    content = f"""
    BATTING PERFORMANCE
    Match: {safe_str(row['match'])}
    Player: {safe_str(row['batsmanName'])}
    Team: {safe_str(row['teamInnings'])}
    Runs Scored: {safe_str(row['runs'])}
    Balls Faced: {safe_str(row['balls'])}
    Strike Rate: {safe_str(row['SR'])}
    Fours: {safe_str(row['4s'])}
    Sixes: {safe_str(row['6s'])}
    Status: {safe_str(row['out/not_out'])}
    """

    docs.append(Document(page_content=content.strip()))

# ==========================
# 1️⃣ MATCHES DATA (Updated)
# ==========================
matches_df = pd.read_csv("matches.csv")

for _, row in matches_df.iterrows():
    content = f"""
    MATCH DETAILS
    Match Number: {safe_str(row.get('match_number', 'N/A'))}
    Season: {safe_str(row['season'])}
    Teams: {safe_str(row['team1'])} vs {safe_str(row['team2'])}
    Date: {safe_str(row['date'])}
    Venue: {safe_str(row['venue'])}, {safe_str(row['city'])}
    Toss: {safe_str(row['toss_winner'])} elected to {safe_str(row['toss_decision'])}
    Winner: {safe_str(row['winner'])} by {safe_str(row['winner_runs'])} runs / {safe_str(row['winner_wickets'])} wickets
    Player of Match: {safe_str(row['player_of_match'])}
    Umpires: {safe_str(row['umpire1'])}, {safe_str(row['umpire2'])}
    Match Type: {safe_str(row['match_type'])}
    """
    docs.append(Document(page_content=content.strip()))

# ==========================
# 2️⃣ DELIVERIES DATA (Updated)
# ==========================
deliveries_df = pd.read_csv("deliveries.csv")

# Note: Deliveries can be huge. Consider sampling or filtering if performance drops.
for _, row in deliveries_df.iterrows():
    # Detect if a wicket happened
    wicket_info = f"Wicket! {row['player_dismissed']} ({row['wicket_type']})" if pd.notna(row['player_dismissed']) else "No wicket"
    
    content = f"""
    BALL EVENT
    Match ID: {safe_str(row['match_id'])}
    Innings: {safe_str(row['innings'])}
    Ball: {safe_str(row['ball'])}
    Batting Team: {safe_str(row['batting_team'])}
    Bowling Team: {safe_str(row['bowling_team'])}
    Striker: {safe_str(row['striker'])}
    Bowler: {safe_str(row['bowler'])}
    Runs off Bat: {safe_str(row['runs_off_bat'])}
    Extras: {safe_str(row['extras'])}
    Dismissal: {wicket_info}
    """
    docs.append(Document(page_content=content.strip()))


# ==========================
# 3️⃣ BOWLING SUMMARY DATA
# ==========================

bowling_df = pd.read_csv("Bowling summaries for every match.csv")

for _, row in bowling_df.iterrows():
    content = f"""
    BOWLING PERFORMANCE
    Match: {safe_str(row['match'])}
    Player: {safe_str(row['bowlerName'])}
    Team: {safe_str(row['bowlingTeam'])}
    Overs Bowled: {safe_str(row['overs'])}
    Runs Conceded: {safe_str(row['runsConceded'])}
    Wickets Taken: {safe_str(row['wickets'])}
    Economy Rate: {safe_str(row['economy'])}
    """

    docs.append(Document(page_content=content.strip()))

print("Total raw documents:", len(docs))


# ======================
# Chunking
# ======================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=80
)

docs = splitter.split_documents(docs)

print("Total chunks:", len(docs))

# ======================
# Embeddings
# ======================

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en-v1.5"
)

if os.path.exists("faiss_index/index.faiss"):
    vector_db = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )
else:
    vector_db = FAISS.from_documents(docs, embeddings)
    vector_db.save_local("faiss_index")

vector_retriever = vector_db.as_retriever(search_kwargs={"k": 10})

# ======================
# BM25 (keyword search)
# ======================

bm25_retriever = BM25Retriever.from_documents(docs)
bm25_retriever.k = 10

# ======================
# Cross-Encoder Reranker
# ======================

reranker = CrossEncoder("BAAI/bge-reranker-base")

# ======================
# Better LLM
# ======================

llm = Ollama(model="llama3:8b", temperature=0)

# ======================
# HYBRID SEARCH FUNCTION
# ======================

def hybrid_search(query):

    vec_docs = vector_retriever.get_relevant_documents(query)
    bm_docs = bm25_retriever.get_relevant_documents(query)

    combined = list({doc.page_content: doc for doc in vec_docs + bm_docs}.values())

    pairs = [(query, doc.page_content) for doc in combined]
    scores = reranker.predict(pairs)

    ranked_docs = [
        doc for _, doc in sorted(
            zip(scores, combined),
            key=lambda x: x[0],
            reverse=True
        )
    ]

    return ranked_docs[:5]

# ======================
# QA LOOP
# ======================

print("\n=== Advanced T20 WC AI Ready ===\n")

while True:
    query = input("You: ")
    if query.lower() == "exit":
        break

    top_docs = hybrid_search(query)

    context = "\n\n".join([d.page_content for d in top_docs])

    prompt = f"""
You are a T20 World Cup 2024 statistics expert.

Answer strictly using the context below.
If not found, say: "Not available in dataset."

Context:
{context}

Question:
{query}

Answer:
"""

    response = llm.invoke(prompt)
    print("\nAI:", response, "\n")
