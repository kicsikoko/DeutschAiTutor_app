import os
import json
import sqlite3
import asyncio
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Környezeti változók betöltése a .env fájlból
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("Hiba: GEMINI_API_KEY nem található a .env fájlban!")

client = genai.Client(api_key=GEMINI_API_KEY)

app = FastAPI(title="Deutsch A2 Context & Tutor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Statikus mappák csatolása a PWA / Frontendhez
app.mount("/static", StaticFiles(directory="static"), name="static")

def init_db():
    conn = sqlite3.connect("deutsch_learning.db")
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS vocabulary (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            german_word TEXT NOT NULL,
            word_type TEXT,
            article TEXT,
            plural TEXT,
            conjugation_notes TEXT,
            hungarian_translation TEXT NOT NULL,
            example_sentences TEXT,
            grammar_explanation TEXT,
            level INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# --- PYDANTIC SCHEMAS ---
class WordAnalysisRequest(BaseModel):
    query: str

class WordAnalysisResponse(BaseModel):
    german_word: str
    word_type: str  # "noun", "verb", "adjective", "other"
    article: str  # "der", "die", "das", vagy üres string
    plural: str  # pl. "-e", "-en", "-¨e" vagy üres string
    conjugation_notes: str  # pl. "ruft an, hat angerufen (+Akk)"
    hungarian_translation: str
    example_sentences: List[str]  # 2-3 példamondat magyar fordítással
    grammar_explanation: str  # Rövid A2 nyelvtani magyarázat magyarul

class SaveWordRequest(BaseModel):
    german_word: str
    word_type: str
    article: str = ""
    plural: str = ""
    conjugation_notes: str = ""
    hungarian_translation: str
    example_sentences: List[str]
    grammar_explanation: str = ""

# --- ENDPOINTS ---

@app.get("/")
def read_root():
    """Visszaadja a PWA frontend felületet (static/index.html)."""
    return FileResponse("static/index.html")

@app.post("/api/analyze", response_model=WordAnalysisResponse)
async def analyze_word(req: WordAnalysisRequest):
    """Meghívja a Gemini API-t automatikus újrapróbálkozással (retry) és modell-tartalékolással."""
    word = req.query.strip()
    if not word:
        raise HTTPException(status_code=400, detail="Üres kifejezést adtál meg!")

    prompt = f"""
    Elemzed ezt a német kifejezést vagy mondatot a magyarul tanuló A2 szintű diáknak: "{word}"
    
    Add meg a következőket:
    - german_word: A pontos német szó alapalaki formában (vagy a kifejezés).
    - word_type: "noun", "verb", "adjective" vagy "other".
    - article: Főnév esetén "der", "die", vagy "das". Egyébként üres string "".
    - plural: Főnév esetén a többes szám jele (pl. "-e", "-en", "-¨e"). Egyébként üres string "".
    - conjugation_notes: Ige esetén E/3 jelen idő, Präteritum és Perfekt alak + vonzat (pl. "ruft an, hat angerufen (+Akkusativ)"). Főnévnél/másnál üres string "".
    - hungarian_translation: Pontos magyar fordítás.
    - example_sentences: 2-3 életszerű, osztrák/német A2 mindennapi példamondat magyar fordítással zárójelben.
    - grammar_explanation: Rövid, 1-2 mondatos magyar nyelvtani magyarázat (pl. elváló igekötő, Dativ-ot vonzó prepozíció, stb.).
    """

    candidate_models = ['gemini-3.5-flash-lite', 'gemini-3.8-flash']
    last_exception = None

    for model_name in candidate_models:
        for attempt in range(3):
            try:
                print(f"Kapcsolódás: {model_name} (próbálkozás: {attempt + 1}/3)...")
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
                    data = json.loads(response.text)
                    return data
            except Exception as e:
                last_exception = e
                err_str = str(e)
                print(f"⚠️ {model_name} hiba ({err_str})")
                
                if "503" in err_str or "UNAVAILABLE" in err_str:
                    print("Túlterheltség (503), várakozás 1.5 másodpercet az újrapróbálkozás előtt...")
                    await asyncio.sleep(1.5)
                    continue
                else:
                    break

    raise HTTPException(
        status_code=500, 
        detail=f"Nem sikerült kapcsolódni a Gemini API-hoz. Utolsó hiba: {str(last_exception)}"
    )
@app.post("/api/words/save")
def save_word(word: SaveWordRequest):
    conn = sqlite3.connect("deutsch_learning.db")
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO vocabulary 
        (german_word, word_type, article, plural, conjugation_notes, hungarian_translation, example_sentences, grammar_explanation)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        word.german_word,
        word.word_type,
        word.article,
        word.plural,
        word.conjugation_notes,
        word.hungarian_translation,
        json.dumps(word.example_sentences, ensure_ascii=False),
        word.grammar_explanation
    ))
    conn.commit()
    word_id = cursor.lastrowid
    conn.close()
    return {"status": "success", "id": word_id}

@app.get("/api/words")
def get_all_words():
    conn = sqlite3.connect("deutsch_learning.db")
    cursor = conn.cursor()
    cursor.execute("SELECT id, german_word, article, hungarian_translation, example_sentences, grammar_explanation FROM vocabulary ORDER BY id DESC")
    rows = cursor.fetchall()
    conn.close()
    
    words = []
    for r in rows:
        words.append({
            "id": r[0],
            "german_word": r[1],
            "article": r[2],
            "hungarian_translation": r[3],
            "example_sentences": json.loads(r[4]) if r[4] else [],
            "grammar_explanation": r[5]
        })
    return words

# --- ÉS ÚJ PYDANTIC SCHEMAS A NYELVTANHOZ ---
class GrammarCheckRequest(BaseModel):
    sentence: str

class GrammarCheckResponse(BaseModel):
    original_sentence: str
    is_correct: bool
    corrected_sentence: str
    explanation: str
    grammar_points: List[str]

# --- ÚJ ENDPOINT: NYELVTAN ÉS MONDATELLENŐRZÉS ---

@app.post("/api/grammar/check", response_model=GrammarCheckResponse)
async def check_grammar(req: GrammarCheckRequest):
    """Elemzi a felhasználó által beírt német mondatot, kijavítja a hibákat és elmagyarázza a nyelvtant."""
    sentence = req.sentence.strip()
    if not sentence:
        raise HTTPException(status_code=400, detail="Üres mondatot adtál meg!")

    prompt = f"""
    Elemzed ezt a német mondatot egy magyarul tanuló A2/B1 szintű diáknak: "{sentence}"

    Add meg a választ szigorúan JSON-ben:
    - original_sentence: A beírt mondat.
    - is_correct: True, ha a mondat nyelvtanilag és szórendileg 100%-ban helyes, egyébként False.
    - corrected_sentence: A helyes német mondat (ha eredetileg is jó volt, akkor megegyezik a beírttal).
    - explanation: Részletes magyar nyelvtani magyarázat a hibákról vagy a szerkezetről (pl. igehelyzet, Dativ/Akkusativ prepozíciók, elváló igék, Nebensatz szabályok).
    - grammar_points: A mondatban előforduló fő nyelvtani elemek listája (pl. ["Dativ prepozíció (mit)", "Perfekt igealak", "Verb an Position 2"]).
    """

    candidate_models = ['gemini-3.5-flash-lite', 'gemini-3.8-flash']
    last_exception = None

    for model_name in candidate_models:
        for attempt in range(3):
            try:
                print(f"Nyelvtanelemzés ({model_name}, próbálkozás: {attempt + 1}/3)...")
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
                err_str = str(e)
                if "503" in err_str or "UNAVAILABLE" in err_str:
                    await asyncio.sleep(1.5)
                    continue
                else:
                    break

    raise HTTPException(
        status_code=500, 
        detail=f"Nem sikerült kapcsolódni a Gemini API-hoz: {str(last_exception)}"
    )

class RandomPracticeRequest(BaseModel):
    topic: Optional[str] = "Általános mindennapi A2 szókincs (Ausztria/Németország)"

class RandomPracticeResponse(BaseModel):
    words: List[WordAnalysisResponse]

@app.post("/api/practice/random", response_model=RandomPracticeResponse)
async def get_random_practice_words(req: RandomPracticeRequest):
    """Generál 6 véletlenszerű, életszerű A2-es német szót a választott témakörben."""
    topic = req.topic.strip() if req.topic else "Általános mindennapi A2 szókincs"

    prompt = f"""
    Generálj 6 darab változatos, életszerű, az ausztriai/németországi mindennapokban és A2-es nyelvvizsgán (ÖIF/Goethe) gyakran előforduló német szót vagy kifejezést ebben a témakörben: "{topic}".
    Legyen köztük vegyesen főnév, ige és melléknév is! Ne csak a legbanálisabb A1-es szavakat (mint Haus, Hund, gehen) add meg, hanem valódi A2-es szintűeket.

    Minden egyes szóhoz töltsd ki pontosan a sémát:
    - german_word: A német szó alapalakban.
    - word_type: "noun", "verb", "adjective" vagy "other".
    - article: Főnévnél "der", "die" vagy "das", egyébként "".
    - plural: Főnévnél a többes szám jele (pl. "-e", "-en", "-¨er"), egyébként "".
    - conjugation_notes: Igénél E/3 jelen idő, Präteritum és Perfekt alak + vonzat (pl. "bewirbt sich, bewarb sich, hat sich beworben (+um)"), egyébként "".
    - hungarian_translation: Pontos magyar fordítás.
    - example_sentences: 1-2 rövid, tipikus A2-es példamondat magyar fordítással zárójelben.
    - grammar_explanation: 1 mondatos magyar nyelvtani tipp a szó használatához.
    """

    candidate_models = ['gemini-3.5-flash-lite', 'gemini-3.8-flash']
    last_exception = None

    for model_name in candidate_models:
        for attempt in range(3):
            try:
                print(f"Random A2 szavak generálása ({model_name}, próba: {attempt + 1}/3)...")
                response = await client.aio.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=RandomPracticeResponse,
                        temperature=0.8,  # Magasabb kreativitás, hogy ne mindig ugyanazokat dobja
                    ),
                )
                if response.text:
                    return json.loads(response.text)
            except Exception as e:
                last_exception = e
                err_str = str(e)
                if "503" in err_str or "UNAVAILABLE" in err_str:
                    await asyncio.sleep(1.5)
                    continue
                else:
                    break

    raise HTTPException(
        status_code=500,
        detail=f"Nem sikerült random szavakat generálni: {str(last_exception)}"
    )class RandomPracticeRequest(BaseModel):
    topic: Optional[str] = "Általános mindennapi A2 szókincs (Ausztria/Németország)"

class RandomPracticeResponse(BaseModel):
    words: List[WordAnalysisResponse]

@app.post("/api/practice/random", response_model=RandomPracticeResponse)
async def get_random_practice_words(req: RandomPracticeRequest):
    """Generál 6 véletlenszerű, életszerű A2-es német szót a választott témakörben."""
    topic = req.topic.strip() if req.topic else "Általános mindennapi A2 szókincs"

    prompt = f"""
    Generálj 6 darab változatos, életszerű, az ausztriai/németországi mindennapokban és A2-es nyelvvizsgán (ÖIF/Goethe) gyakran előforduló német szót vagy kifejezést ebben a témakörben: "{topic}".
    Legyen köztük vegyesen főnév, ige és melléknév is! Ne csak a legbanálisabb A1-es szavakat (mint Haus, Hund, gehen) add meg, hanem valódi A2-es szintűeket.

    Minden egyes szóhoz töltsd ki pontosan a sémát:
    - german_word: A német szó alapalakban.
    - word_type: "noun", "verb", "adjective" vagy "other".
    - article: Főnévnél "der", "die" vagy "das", egyébként "".
    - plural: Főnévnél a többes szám jele (pl. "-e", "-en", "-¨er"), egyébként "".
    - conjugation_notes: Igénél E/3 jelen idő, Präteritum és Perfekt alak + vonzat (pl. "bewirbt sich, bewarb sich, hat sich beworben (+um)"), egyébként "".
    - hungarian_translation: Pontos magyar fordítás.
    - example_sentences: 1-2 rövid, tipikus A2-es példamondat magyar fordítással zárójelben.
    - grammar_explanation: 1 mondatos magyar nyelvtani tipp a szó használatához.
    """

    candidate_models = ['gemini-3.5-flash-lite', 'gemini-3.8-flash']
    last_exception = None

    for model_name in candidate_models:
        for attempt in range(3):
            try:
                print(f"Random A2 szavak generálása ({model_name}, próba: {attempt + 1}/3)...")
                response = await client.aio.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=RandomPracticeResponse,
                        temperature=0.8,  # Magasabb kreativitás, hogy ne mindig ugyanazokat dobja
                    ),
                )
                if response.text:
                    return json.loads(response.text)
            except Exception as e:
                last_exception = e
                err_str = str(e)
                if "503" in err_str or "UNAVAILABLE" in err_str:
                    await asyncio.sleep(1.5)
                    continue
                else:
                    break

    raise HTTPException(
        status_code=500,
        detail=f"Nem sikerült random szavakat generálni: {str(last_exception)}"
    )