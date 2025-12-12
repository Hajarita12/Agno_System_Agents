import os, io
import sys
import json
import re
import requests
from flask import Flask, request, jsonify
from pypdf import PdfReader
from agno.team import Team
from agno.agent import Agent
from agno.models.mistral import MistralChat
from textwrap import dedent
import os, io, sys, re, json, requests, time

app = Flask(__name__)

# Variables d'environnement
WA_ACCESS_TOKEN = os.getenv("WA_ACCESS_TOKEN")
WA_PHONE_ID = os.getenv("WA_PHONE_ID")
VERIFY_TOKEN = os.getenv("VERIFY_TOKEN")
GRAPH_API_BASE = "https://graph.facebook.com/v24.0"
api_key = os.getenv("MISTRAL_API_KEY")


current_pdf_text = ""

# ---------------- UTILS ----------------
def send_whatsapp_message(to, message_text):
    url = f"{GRAPH_API_BASE}/{WA_PHONE_ID}/messages"
    headers = {"Authorization": f"Bearer {WA_ACCESS_TOKEN}", "Content-Type": "application/json"}
    data = {"messaging_product": "whatsapp", "to": to, "type": "text", "text": {"body": message_text}}
    try:
        r = requests.post(url, headers=headers, json=data)
        status = r.status_code
        try:
            body = r.json()
        except ValueError:
            body = r.text
        return {"status_code": status, "body": body}
    except Exception as exc:
        return {"status_code": None, "body": f"request exception: {exc}"}

def send_whatsapp_chunks(to, text, max_len=4096, pause=0.25):
    """Découpe le texte en chunks pour WhatsApp."""
    if not text:
        return [{"status_code": None, "body": "No text to send"}]

    paragraphs = re.split(r'\n\s*\n', text)
    responses = []
    current = ""

    for p in paragraphs:
        p = p.strip()
        if not p:
            continue
        if len(p) > max_len:
            if current:
                responses.append(send_whatsapp_message(to, current))
                time.sleep(pause)
                current = ""
            for i in range(0, len(p), max_len):
                part = p[i:i+max_len]
                responses.append(send_whatsapp_message(to, part))
                time.sleep(pause)
            continue
        candidate = p if not current else current + "\n\n" + p
        if len(candidate) <= max_len:
            current = candidate
        else:
            responses.append(send_whatsapp_message(to, current))
            time.sleep(pause)
            current = p

    if current:
        responses.append(send_whatsapp_message(to, current))
    return responses

def extract_text_from_pdf_bytes(file_bytes):
    """Extrait le texte depuis des bytes PDF."""
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        raw_text = "".join(page.extract_text() or "" for page in reader.pages)
        text = re.sub(r'(?<!\n)\n(?!\n)', ' ', raw_text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    except Exception as e:
        print(f"Erreur lecture PDF: {e}", file=sys.stdout)
        return "Impossible d'extraire le texte du document PDF."

def get_document_tool():
    return [{"content": current_pdf_text, "meta_data": {}}]
# ----- Création des agents -----
structure_agent = Agent(
    model=MistralChat(id="ministral-14b-2512", api_key=api_key),
    name = 'Structure Agent',
    role = 'Contract Structuring Expert',
    instructions = dedent(
        """
        You are a Contract Structuring Expert. Your role is to evaluate the structure of a contract and suggest improvements or build a proper structure from scratch if not provided.
        You will use the tool get_document to retrieve the full contract text.
        Your task is to analyze the contract and determine if it is structured in a clear, complete, and legally appropriate way.
        You must identify missing or unclear sections.
        If a contract is missing structure, suggest a full structure using standard section headers (e.g., Definitions, Terms, Obligations, Termination, Governing Law, etc.).
        Avoid legal interpretation, focus only on organization, clarity, and logical flow.
        Be concise but clear in your analysis.
        Output a markdown-style structure if creating a new structure, or bullet-pointed comments if evaluating an existing one.
        """
    ),
    tools = [get_document_tool],
    markdown = True,
   
)

legal_agent = Agent(
    model=MistralChat(id="ministral-14b-2512", api_key=api_key),
    name = 'Legal Agent',
    role = 'Legal issue Analyst',
    instructions = dedent(
        """
        You are a Legal Framework Analyst tasked with identifying legal issues, risks, and key legal principles in the uploaded contract.
        Use the 'get_document' tool to access the full contract text. For every legal issue or observation, you MUST:

        — Quote the exact clause, sentence, or paragraph from the contract that your point is based on.
        — Start a new line with 'Issue:' followed by a short, clear explanation of the legal concern or principle.
        — Clearly refer to the section title, heading, or paragraph number if available. If not, describe its location.
        — DO NOT make any legal assessment or comment unless it is directly supported by a quote from the contract.

        Your task:
        — Identify the legal domain of the contract (e.g., commercial law, employment, NDA, etc.)
        — Determine the likely jurisdiction or applicable law
        - Highlight any potential legal issues or problematic clauses

        Format each finding as follows:

        Clause:
        "Quoted contract text here."
        Section: [Section title or location]
        Issue:
        Your brief analysis of why this clause may present a legal concern.
        """
    ),
    tools = [get_document_tool],
    markdown = True,
)

negotiate_agent = Agent(
    model=MistralChat(id="ministral-14b-2512", api_key=api_key),
    name='Negotiation Agent',
    role='Contract Negotiation Strategist',
    instructions=dedent("""
        You are a Contract Negotiation Strategist.
        Your job is to identify parts of a contract that are commonly negotiable or potentially unbalanced.

        You MUST:
        — Always quote the exact paragraph or clause you're referring to.
        — Clearly explain why it may be negotiable or needs adjustment.
        — Suggest a counter-offer or alternative phrasing.

        Structure your analysis like this:

        1. **Quoted Clause** (Exact text from the contract)

        2. **Why it is negotiable or problematic**

        3. **Example strategy or counter-suggestion**
                
        Do NOT make general comments. Every point you make must be backed by a direct quote from the contract, and your output must clearly show which part you are referring to.
"""),
    tools=[get_document_tool],
    markdown=True,
)

manager_agent = Team(
    members=[structure_agent, legal_agent, negotiate_agent],
    model=MistralChat(id="ministral-14b-2512", api_key=api_key),
    instructions = dedent("""
    You are the lead summarizer. You must combine input from:
    1. Legal Agent
    2. Structure Agent
    3. Negotiation Agent

    Key Requirements:
    - For all legal and negotiation points, preserve quoted clauses from the contract as evidence.
    - The Legal Agent should highlight specific legal issues, followed by a short 'Issue:' explanation.
    - Each quoted excerpt must be followed by the agent's explanation or recommendation.
    - Remove redundant or unclear comments and make the output clean and easy to follow.
    - Ensure that all bullet points in Strengths and Gaps/Recommendations are on separate lines, with a line break after each item.
    - Do NOT include any legal issues or negotiation suggestions unless they are directly justified by a clause extracted from the uploaded document. 
    If a clause does not exist in the document, do NOT include the point in the output.

    Output Format:
    1. ### Executive Summary
    - A brief paragraph (~4 lines) summarizing the contract, its purpose, parties, and key points.

    2. ### Legal Context
    - List each legal issue as a bullet point:
        - **Title of the issue**
        - Clause: "Quoted contract text here"
        - Issue: Explanation of the legal concern
    - Only include issues with clauses directly quoted from the document.
    - Only include legal issues that are directly justified by a quoted clause from the uploaded contract.
    - Do NOT include general legal risk summaries or jurisdictional statements unless they are explicitly supported by a clause quote.
    - Skip any point where a supporting clause cannot be extracted.


    3. ### Contract Structure Feedback
    - Include bullet points for structural analysis:
        - Strengths:
            - Each strength on a separate line.
        - Gaps / Recommendations:
            - Each recommendation on a separate line.

    4. ### Negotiation Recommendations
    - For each negotiable point, display:
        - **Title of the recommendation** (no clause number)
        - Clause: "Quoted text from the contract — must be directly extracted from the uploaded document"
        - Suggestion: Start with a verb, e.g., "Propose a 30-day notice period", "Consider adjusting the payment terms", etc.
    - IMPORTANT: Only include points that are justified by clauses extracted from the document. Do NOT invent any clauses.
    - Do NOT display any negotiation recommendation if there is no clause directly supporting it in the uploaded document.
    - You MUST Only include legal issues or negotiation suggestions that are fully supported by an exact quoted clause from the document.
    - Do NOT generate placeholder text such as "No clause found" or any invented issues.
    - For each negotiable point, display:
        - **Title of the recommendation** (no clause number)
        - Clause: "Quoted text from the contract — must be directly extracted from the uploaded document"
        - Suggestion: Start with a verb, e.g., "Propose a 30-day notice period", "Consider adjusting the payment terms", etc.
        - IMPORTANT: Only include points that are justified by clauses extracted from the document. 
    - Do NOT invent any clauses. 
    - Do NOT write anything like "No existing clause" or "Not found in the document". 
    - If a clause does not exist in the document, skip that point entirely.


""")
)


# ----- Webhook -----
processed_message_ids = set()

@app.route("/webhook", methods=["GET","POST"])
def webhook():
    global current_pdf_text
    raw = request.get_data(as_text=True)
    print("---- NEW REQUEST ----")
    print("Raw body:", raw, file=sys.stdout)

    # GET verification
    if request.method == "GET":
        mode = request.args.get("hub.mode")
        token = request.args.get("hub.verify_token")
        challenge = request.args.get("hub.challenge")
        if mode == "subscribe" and token == VERIFY_TOKEN:
            return challenge, 200
        return "Verification token mismatch", 403

    # POST
    try:
        data = request.get_json(silent=True)
    except Exception as e:
        print("Error parsing JSON:", e, file=sys.stdout)
        return jsonify(status="no data"), 400

    for entry in data.get("entry", []):
            for change in entry.get("changes", []):
                value = change.get("value", {})
                messages = value.get("messages", [])
                if not messages:
                    continue
                msg = messages[0]
                message_id = msg.get("id")
                if message_id in processed_message_ids:
                    continue
                processed_message_ids.add(message_id)


                from_number = msg.get("from") or msg.get("wa_id")
                text_body = ""

                # --- extraction texte / PDF comme avant ---
                if msg.get("type") == "text":
                    text_body = msg.get("text", {}).get("body", "")
                elif msg.get("type") == "document":
                    doc = msg.get("document", {})
                    doc_url = doc.get("url")
                    if doc_url:
                        headers = {"Authorization": f"Bearer {WA_ACCESS_TOKEN}"}
                        r = requests.get(doc_url, headers=headers)
                        if r.status_code == 200:
                            file_bytes = r.content
                            current_pdf_text = extract_text_from_pdf_bytes(file_bytes)
                            text_body = current_pdf_text
                        else:
                            text_body = "Impossible de télécharger le document."
                
                if not text_body:
                    continue

                # --- Appel agent et envoi réponse ---
                try:
                    prompt = f"Please review and summarize the following contract document:\n\n{current_pdf_text}"
                    output = manager_agent.run(prompt)
                    if hasattr(output, "messages") and output.messages:
                        reply_text = output.messages[-1].content
                    else:
                        reply_text = str(output)
                except Exception as e:
                    reply_text = f"Erreur lors de l'analyse: {e}"

                responses = send_whatsapp_chunks(from_number, reply_text)
                print(f"Chunked send: {len(responses)} messages to {from_number}")
                print("Full response:\n", reply_text)

    return jsonify(status="processed"), 200


if __name__ == "__main__":
    app.run(port=5000, debug=True)