import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.schema import Document

# --- STEP 1: LOAD AND PROCESS DATA ---
print("--- Loading and Processing Data... ---")

docs = []

# 1. Process Match Summary
try:
    match_df = pd.read_csv("Match Summary.csv")
    for _, row in match_df.iterrows():
        content = (
            f"Match {row['Match No.']} held on {row['Match Date']} at {row['Venue']}. "
            f"{row['1st Team']} vs {row['2nd Team']}. "
            f"Winner: {row['Winners']} won by {row['Winning Margin']} {row['Won by']}. "
            f"Top Scorer: {row['Top Scorer']}. Best Bowler: {row['Best Bowler']}. "
            f"Man of the Match: {row['Player Of The Match']}."
        )
        docs.append(Document(page_content=content, metadata={"source": "match_summary"}))
except Exception as e:
    print(f"Warning: Could not load Match Summary.csv: {e}")

# 2. Process Batting Summary
try:
    batting_df = pd.read_csv("Batting summaries for every match.csv")
    for _, row in batting_df.iterrows():
        content = (
            f"In the match {row['match']}, batsman {row['batsmanName']} ({row['teamInnings']}) "
            f"scored {row['runs']} runs off {row['balls']} balls. "
            f"Strike Rate: {row['SR']}. 4s: {row['4s']}, 6s: {row['6s']}. "
            f"Status: {row['out/not_out']}."
        )
        docs.append(Document(page_content=content, metadata={"source": "batting_summary"}))
except Exception as e:
    print(f"Warning: Could not load Batting summaries.csv: {e}")

# 3. Process Bowling Summary
try:
    bowling_df = pd.read_csv("Bowling summaries for every match.csv")
    for _, row in bowling_df.iterrows():
        content = (
            f"In the match {row['match']}, bowler {row['bowlerName']} ({row['bowlingTeam']}) "
            f"took {row['wickets']} wickets for {row['runsConceded']} runs in {row['overs']} overs. "
            f"Economy Rate: {row['economy']}."
        )
        docs.append(Document(page_content=content, metadata={"source": "bowling_summary"}))
except Exception as e:
    print(f"Warning: Could not load Bowling summaries.csv: {e}")

# 4. Process Player Info
try:
    player_df = pd.read_csv("Player_Info with Images T20 WC 2024.csv")
    for _, row in player_df.iterrows():
        content = (
            f"Player Profile: {row['name']} plays for {row['team']}. "
            f"Role: {row['role']}. Batting Style: {row['batting_style']}. "
            f"Bowling Style: {row['bowling_style']}."
        )
        docs.append(Document(page_content=content, metadata={"source": "player_info"}))
except Exception as e:
    print(f"Warning: Could not load Player Info.csv: {e}")

print(f"--- Processed {len(docs)} data points into the Knowledge Base ---")

# --- STEP 2: BUILD VECTOR STORE ---
print("--- Embedding Data (this might take a minute)... ---")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_db = FAISS.from_documents(docs, embeddings)

# --- STEP 3: SETUP RAG SYSTEM ---
print("--- Initializing AI Model (Phi-3)... ---")
llm = Ollama(model="phi3", temperature=0.1)  # Low temp for factual accuracy

retriever = vector_db.as_retriever(search_kwargs={"k": 5}) # Retrieve top 5 most relevant facts

rag_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=False
)

# --- STEP 4: INTERACTIVE LOOP ---
print("\n=== T20 World Cup 2024 AI Expert Ready! ===")
print("Try asking: 'Who was the top scorer in the final?' or 'How did Bumrah perform against Pakistan?'")
print("Type 'exit' to quit.\n")

while True:
    query = input("You: ")
    if query.lower() == "exit":
        break
    
    try:
        response = rag_chain.invoke(query)
        print(f"AI: {response['result']}\n")
    except Exception as e:
        print(f"Error: {e}")