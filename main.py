import os
import json
import sqlite3
import asyncio
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai
from google.genai import types
from datetime import datetime

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError("Hiányzik a GEMINI_API_KEY a .env fájlból!")

client = genai.Client(api_key=API_KEY)

app = FastAPI(title="Deutsch A2 Tutor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DB_PATH = "deutsch_learning.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS words (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            german_word TEXT NOT NULL,
            word_type TEXT,
            article TEXT,
            plural TEXT,
            conjugation_notes TEXT,
            hungarian_translation TEXT,
            english_translation TEXT DEFAULT '',
            example_sentences TEXT,
            grammar_explanation TEXT
        )
    """)
    try:
        cursor.execute("ALTER TABLE words ADD COLUMN english_translation TEXT DEFAULT ''")
    except sqlite3.OperationalError:
        pass
    conn.commit()
    conn.close()

init_db()

# --- PYDANTIC SCHEMAS ---
class WordAnalysisRequest(BaseModel):
    query: str
    lang: Optional[str] = "hu"

class WordAnalysisResponse(BaseModel):
    german_word: str
    word_type: str
    article: str
    plural: str
    conjugation_notes: str
    hungarian_translation: str
    english_translation: str = ""
    example_sentences: List[str]
    grammar_explanation: str

class GrammarCheckRequest(BaseModel):
    sentence: str
    lang: Optional[str] = "hu"

class GrammarCheckResponse(BaseModel):
    original_sentence: str
    is_correct: bool
    corrected_sentence: str
    explanation: str
    grammar_points: List[str]

class RandomPracticeRequest(BaseModel):
    topic: Optional[str] = "Általános mindennapi A2 szókincs (Ausztria/Németország)"
    lang: Optional[str] = "hu"

class RandomPracticeResponse(BaseModel):
    words: List[WordAnalysisResponse]


# --- 1. SZÓELEMZÉS ENDPOINT ---
@app.post("/api/analyze", response_model=WordAnalysisResponse)
async def analyze_word(req: WordAnalysisRequest):
    word = req.query.strip()
    if not word:
        raise HTTPException(status_code=400, detail="Empty query / Üres kifejezés!")

    target_lang = "English" if req.lang == "en" else "Hungarian"

    prompt = f"""
    Analyze this German word, phrase, or sentence for an A2-level learner: "{word}"
    The user's active UI language is {target_lang}.

    Return strict JSON matching the schema:
    - german_word: The exact German word in base form (or the expression).
    - word_type: "noun", "verb", "adjective", or "other".
    - article: For nouns "der", "die", or "das". Otherwise "".
    - plural: For nouns the plural ending/form (e.g. "-e", "-en", "-¨e"). Otherwise "".
    - conjugation_notes: For verbs 3rd person singular present, Präteritum, and Perfekt + case/preposition (e.g. "ruft an, hat angerufen (+Akkusativ)"). Otherwise "".
    - hungarian_translation: Accurate Hungarian translation.
    - english_translation: Accurate English translation.
    - example_sentences: 2-3 realistic Austrian/German A2 everyday example sentences with {target_lang} translation in parentheses.
    - grammar_explanation: Concise 1-2 sentence grammar explanation in {target_lang} (e.g. separable prefix, Dativ preposition, etc.).
    """

    candidate_models = ['gemini-3.5-flash-lite', 'gemini-3.8-flash']
    last_exception = None

    for model_name in candidate_models:
        for attempt in range(3):
            try:
                response = await client.aio.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=WordAnalysisResponse,
                        temperature=0.2,
                    ),
                )
                if response.text:
                    return json.loads(response.text)
            except Exception as e:
                last_exception = e
                if "503" in str(e) or "UNAVAILABLE" in str(e):
                    await asyncio.sleep(1.5)
                    continue
                break

    raise HTTPException(status_code=500, detail=f"Gemini API Error: {str(last_exception)}")


# --- 2. MENTÉS ÉS LEKÉRDEZÉS (SQLITE) ---
@app.post("/api/words/save")
def save_word(word: WordAnalysisResponse):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO words (
            german_word, word_type, article, plural,
            conjugation_notes, hungarian_translation, english_translation,
            example_sentences, grammar_explanation
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        word.german_word,
        word.word_type,
        word.article,
        word.plural,
        word.conjugation_notes,
        word.hungarian_translation,
        word.english_translation,
        json.dumps(word.example_sentences, ensure_ascii=False),
        word.grammar_explanation
    ))
    conn.commit()
    conn.close()
    return {"status": "saved"}

@app.get("/api/words")
def get_words():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM words ORDER BY id DESC")
    rows = cursor.fetchall()
    conn.close()

    result = []
    for row in rows:
        item = dict(row)
        item["english_translation"] = item.get("english_translation") or ""
        item["example_sentences"] = json.loads(item["example_sentences"]) if item["example_sentences"] else []
        result.append(item)
    return result


# --- 3. NYELVTAN ÉS MONDATELLENŐRZÉS ---
@app.post("/api/grammar/check", response_model=GrammarCheckResponse)
async def check_grammar(req: GrammarCheckRequest):
    sentence = req.sentence.strip()
    if not sentence:
        raise HTTPException(status_code=400, detail="Empty sentence / Üres mondat!")

    target_lang = "English" if req.lang == "en" else "Hungarian"

    prompt = f"""
    Analyze this German sentence for an A2/B1 learner: "{sentence}"
    Write all explanations and grammar tags in {target_lang}.

    Return strict JSON:
    - original_sentence: The input sentence.
    - is_correct: True if grammatically and syntactically 100% correct, otherwise False.
    - corrected_sentence: The corrected German sentence.
    - explanation: Detailed grammar explanation in {target_lang} covering word order, Dativ/Akkusativ prepositions, separable verbs, or subordinate clauses.
    - grammar_points: List of key grammatical structures present (in {target_lang}, keeping German keywords like Dativ, Perfekt, Nebensatz).
    """

    candidate_models = ['gemini-3.5-flash-lite', 'gemini-3.8-flash']
    last_exception = None

    for model_name in candidate_models:
        for attempt in range(3):
            try:
                response = await client.aio.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=GrammarCheckResponse,
                        temperature=0.2,
                    ),
                )
                if response.text:
                    return json.loads(response.text)
            except Exception as e:
                last_exception = e
                if "503" in str(e) or "UNAVAILABLE" in str(e):
                    await asyncio.sleep(1.5)
                    continue
                break

    raise HTTPException(status_code=500, detail=f"Gemini API Error: {str(last_exception)}")


# --- 4. RANDOM A2 GYAKORLÓ ---
@app.post("/api/practice/random", response_model=RandomPracticeResponse)
async def get_random_practice_words(req: RandomPracticeRequest):
    topic = req.topic.strip() if req.topic else "General everyday A2 vocabulary (Austria/Germany)"
    target_lang = "English" if req.lang == "en" else "Hungarian"

    prompt = f"""
    Generate 6 varied, realistic A2-level German words or expressions frequently used in everyday life in Austria/Germany and on A2 exams (ÖIF/Goethe) in the topic: "{topic}".
    Include a mix of nouns, verbs, and adjectives. Avoid overly trivial A1 words (like Haus, Hund, gehen); choose true A2 vocabulary.
    Write example sentence translations and grammar tips in {target_lang}.

    For each word, strictly populate:
    - german_word: Base German word.
    - word_type: "noun", "verb", "adjective", or "other".
    - article: "der", "die", or "das" for nouns, otherwise "".
    - plural: Plural ending for nouns (e.g. "-e", "-en", "-¨er"), otherwise "".
    - conjugation_notes: For verbs 3rd person singular present, Präteritum, Perfekt + case/preposition, otherwise "".
    - hungarian_translation: Accurate Hungarian translation.
    - english_translation: Accurate English translation.
    - example_sentences: 1-2 short, typical A2 example sentences with {target_lang} translation in parentheses.
    - grammar_explanation: 1-sentence grammar tip in {target_lang}.
    """

    candidate_models = ['gemini-3.5-flash-lite', 'gemini-3.8-flash']
    last_exception = None

    for model_name in candidate_models:
        for attempt in range(3):
            try:
                response = await client.aio.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=RandomPracticeResponse,
                        temperature=0.8,
                    ),
                )
                if response.text:
                    return json.loads(response.text)
            except Exception as e:
                last_exception = e
                if "503" in str(e) or "UNAVAILABLE" in str(e):
                    await asyncio.sleep(1.5)
                    continue
                break

    raise HTTPException(status_code=500, detail=f"Gemini API Error: {str(last_exception)}")

# --- 5. TÖMEGES TXT IMPORTÁLÁS ---
@app.post("/api/words/import")
async def import_words_from_txt(file: UploadFile = File(...), lang: str = "hu"):
    """Beolvas egy .txt szószedetet, 25-ös csomagokban feldolgozza a Geminivel, és elmenti az SQLite adatbázisba."""
    content = await file.read()
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        text = content.decode("latin-1")

    # Sorok tisztítása: üres sorok és Markdown fejlécek/elválasztók kiszűrése
    raw_lines = [
        line.strip().lstrip("*-• ")
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith(("#", "---", "==="))
    ]

    if not raw_lines:
        raise HTTPException(status_code=400, detail="A fájl nem tartalmaz feldolgozható szavakat.")

    # Meglévő német szavak lekérése a duplikációk elkerüléséhez
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT LOWER(german_word) FROM words")
    existing_words = {row[0] for row in cursor.fetchall()}
    conn.close()

    target_lang = "English" if lang == "en" else "Hungarian"
    candidate_models = ['gemini-3.5-flash-lite', 'gemini-3.8-flash']
    batch_size = 25
    imported_count = 0
    skipped_count = 0

    for i in range(0, len(raw_lines), batch_size):
        batch = raw_lines[i:i + batch_size]
        batch_text = "\n".join(batch)
        print(f"Import batch feldolgozása ({i + 1}–{min(i + batch_size, len(raw_lines))} / {len(raw_lines)})...")

        prompt = f"""
        Process this list of German A2 vocabulary entries and return structured JSON matching the schema.
        Write example sentence translations and grammar tips in {target_lang}.

        Input lines:
        {batch_text}

        For each entry, strictly populate:
        - german_word: Base German word or expression (without der/die/das article).
        - word_type: "noun", "verb", "adjective", or "other".
        - article: "der", "die", or "das" for nouns, otherwise "".
        - plural: Plural ending/form for nouns (e.g. "-e", "-en", "-¨e"), otherwise "".
        - conjugation_notes: For verbs 3rd person singular present, Präteritum, Perfekt + case/preposition, otherwise "".
        - hungarian_translation: Accurate Hungarian translation.
        - english_translation: Accurate English translation.
        - example_sentences: 1-2 short, realistic Austrian/German A2 example sentences with {target_lang} translation in parentheses.
        - grammar_explanation: Concise 1-sentence grammar tip in {target_lang}.
        """

        batch_result = None
        for model_name in candidate_models:
            for attempt in range(3):
                try:
                    response = await client.aio.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=RandomPracticeResponse,
                            temperature=0.2,
                        ),
                    )
                    if response.text:
                        batch_result = json.loads(response.text)
                        break
                except Exception as e:
                    if "503" in str(e) or "UNAVAILABLE" in str(e):
                        await asyncio.sleep(1.5)
                        continue
                    break
            if batch_result:
                break

        if not batch_result or "words" not in batch_result:
            continue

        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        for w in batch_result["words"]:
            clean_german = w["german_word"].strip()
            if clean_german.lower() in existing_words:
                skipped_count += 1
                continue

            cursor.execute("""
                INSERT INTO words (
                    german_word, word_type, article, plural,
                    conjugation_notes, hungarian_translation, english_translation,
                    example_sentences, grammar_explanation
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                clean_german,
                w.get("word_type", "other"),
                w.get("article", ""),
                w.get("plural", ""),
                w.get("conjugation_notes", ""),
                w.get("hungarian_translation", ""),
                w.get("english_translation", ""),
                json.dumps(w.get("example_sentences", []), ensure_ascii=False),
                w.get("grammar_explanation", "")
            ))
            existing_words.add(clean_german.lower())
            imported_count += 1
        conn.commit()
        conn.close()

    return {
        "status": "completed",
        "imported": imported_count,
        "skipped": skipped_count
    }

# --- E-MAIL GYAKORLÓ SÉMÁK ---
class EmailTopicRequest(BaseModel):
    email_type: Optional[str] = "mixed"  # "informal", "formal", "mixed"
    lang: Optional[str] = "hu"

class EmailTopicResponse(BaseModel):
    recipient_type: str
    scenario: str
    points: List[str]

class EmailSentenceItem(BaseModel):
    german_word: str
    article: Optional[str] = None
    plural: Optional[str] = None
    word_type: str = "E-Mail Satz"
    hungarian_translation: str
    english_translation: str
    conjugation_notes: Optional[str] = ""
    example_sentences: List[str] = []
    grammar_explanation: Optional[str] = ""

class EmailCheckRequest(BaseModel):
    scenario: str
    points: List[str]
    user_email: str
    lang: Optional[str] = "hu"

class EmailCheckResponse(BaseModel):
    points_covered: List[str]
    corrected_email: str
    feedback: str
    sample_solution: str
    extracted_sentences: List[EmailSentenceItem]


# --- 6. E-MAIL TÉMA GENERÁLÁSA (A2 VIZSGAFORMÁTUM) ---
@app.post("/api/email/topic", response_model=EmailTopicResponse)
async def generate_email_topic(req: EmailTopicRequest):
    target_lang = "English" if req.lang == "en" else "Hungarian"
    style_hint = {
        "informal": "informal email to a friend (e.g., invitation, weekend plans, childhood dream vs. current job/studies, apologizing for being late)",
        "formal": "formal/semi-formal email in Austria (e.g., canceling a hotel/course, doctor appointment, apartment viewing, AMS/employer inquiry)",
        "mixed": "either an informal email to a friend or a formal everyday email in Austria"
    }.get(req.email_type or "mixed", "everyday A2 email")

    prompt = f"""
    Create a realistic ÖIF / Goethe A2 German exam writing task ({style_hint}).
    Write the scenario and the 3-4 bullet points in German (just like on a real A2 exam), and add a short {target_lang} translation in parentheses for each point so the learner understands every requirement clearly.

    Return strict JSON:
    - recipient_type: "Informell (Du)" or "Formell (Sie)"
    - scenario: 2-3 clear sentences in German describing who is writing to whom and why (with {target_lang} translation below or in parentheses).
    - points: List of 3 to 4 mandatory bullet points (Leitpunkte) in German + {target_lang} translation in parentheses.
    """

    candidate_models = ['gemini-3.5-flash-lite', 'gemini-3.8-flash']
    last_exception = None

    for model_name in candidate_models:
        for attempt in range(3):
            try:
                response = await client.aio.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=EmailTopicResponse,
                        temperature=0.85,
                    ),
                )
                if response.text:
                    return json.loads(response.text)
            except Exception as e:
                last_exception = e
                if "503" in str(e) or "UNAVAILABLE" in str(e):
                    await asyncio.sleep(1.5)
                    continue
                break

    raise HTTPException(status_code=500, detail=f"Gemini API Error: {str(last_exception)}")


EMAIL_DB_FILE = DB_PATH

def init_email_history_db():
    conn = sqlite3.connect(EMAIL_DB_FILE)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS email_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            scenario TEXT NOT NULL,
            user_email TEXT NOT NULL,
            corrected_email TEXT NOT NULL,
            feedback TEXT NOT NULL,
            sample_solution TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()

init_email_history_db()

def save_email_history(scenario: str, user_email: str, corrected_email: str, feedback: str, sample_solution: str):
    conn = sqlite3.connect(EMAIL_DB_FILE)
    c = conn.cursor()
    c.execute("""
        INSERT INTO email_history (created_at, scenario, user_email, corrected_email, feedback, sample_solution)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().strftime("%Y-%m-%d %H:%M"),
        scenario,
        user_email,
        corrected_email,
        feedback,
        sample_solution
    ))
    conn.commit()
    conn.close()

@app.get("/api/email/history")
async def get_email_history():
    conn = sqlite3.connect(EMAIL_DB_FILE)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT * FROM email_history ORDER BY id DESC LIMIT 50")
    rows = [dict(r) for r in c.fetchall()]
    conn.close()
    return rows


# --- 7. E-MAIL ELLENŐRZÉS ÉS ÉRTÉKELÉS ---
@app.post("/api/email/check", response_model=EmailCheckResponse)
async def check_user_email(req: EmailCheckRequest):
    if not req.user_email.strip():
        raise HTTPException(status_code=400, detail="Üres e-mail szöveg!")

    target_lang = "English" if req.lang == "en" else "Hungarian"
    points_str = "\n".join([f"- {p}" for p in req.points])

    prompt = f"""
    You are an encouraging, precise German A2 exam tutor in Austria.
    Evaluate the student's German email based on this task:

    Scenario: {req.scenario}
    Required points:
    {points_str}

    Student's email:
    "{req.user_email}"

    Return strict JSON:
    - points_covered: For each required point, return a short status string starting with "✅" (if covered) or "❌" (if missing/unclear) followed by the point name in {target_lang}.
    - corrected_email: The student's full email corrected into natural, grammatically accurate A2 German (keeping their original ideas and tone, fixing greeting/sign-off register Du vs. Sie if needed).
    - feedback: Detailed, supportive explanation in {target_lang} pointing out grammar errors (word order, cases, verb forms, Du/Sie consistency) and praising what they did well.
    - sample_solution: A clean, natural A2 model answer (50-70 words) covering all points.
    - extracted_sentences: Extract each meaningful corrected German sentence from `corrected_email` (skip trivial 1-2 word greetings/names like "Liebe Sophie," or "Bence", keep useful full sentences). For each sentence provide:
      - german_word: the corrected German sentence
      - article: null
      - plural: null
      - word_type: "E-Mail Satz"
      - hungarian_translation: natural Hungarian translation
      - english_translation: natural English translation
      - conjugation_notes: ""
      - example_sentences: []
      - grammar_explanation: brief 1-sentence grammar note in {target_lang} (or "" if straightforward)
    """

    candidate_models = ['gemini-3.5-flash-lite', 'gemini-3.8-flash']
    last_exception = None

    for model_name in candidate_models:
        for attempt in range(3):
            try:
                response = await client.aio.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=EmailCheckResponse,
                        temperature=0.2,
                    ),
                )
                if response.text:
                    result = json.loads(response.text)
                    save_email_history(
                        scenario=req.scenario,
                        user_email=req.user_email,
                        corrected_email=result.get("corrected_email", ""),
                        feedback=result.get("feedback", ""),
                        sample_solution=result.get("sample_solution", "")
                    )
                    return result
            except Exception as e:
                last_exception = e
                if "503" in str(e) or "UNAVAILABLE" in str(e):
                    await asyncio.sleep(1.5)
                    continue
                break

    raise HTTPException(status_code=500, detail=f"Gemini API Error: {str(last_exception)}")

# --- STATIKUS FÁJLOK KISZOLGÁLÁSA ---
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def read_index():
    return FileResponse("static/index.html")