from flask import Flask, render_template, request, redirect, url_for, session
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy.sql import func
import os
import unicodedata
import re

# --- Fuzzy: RapidFuzz (opcjonalnie; jeśli brak, użyjemy fallbacku) ---
try:
    from rapidfuzz import fuzz
    HAS_RAPIDFUZZ = True
except Exception:
    HAS_RAPIDFUZZ = False

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or 'super secret key'

# --- Baza danych (SQLite w katalogu aplikacji) ---
basedir = os.path.abspath(os.path.dirname(__file__))
db_path = os.path.join(basedir, 'quiz.db')
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + db_path
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# --- Model wyniku ---
class Result(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), nullable=False)
    score = db.Column(db.Integer, nullable=False)
    timestamp = db.Column(db.DateTime(timezone=True), server_default=func.now())

    def __repr__(self):
        return f'<Result {self.username} {self.score}>'

def _ensure_db():
    with app.app_context():
        db.create_all()

_ensure_db()

# --- Pytania do quizu (4 zamknięte + 1 otwarte) ---
quiz_questions = [
    {
        'id': 1,
        'question': 'Jaki będzie wynik działania kodu w Pythonie?  print(type([]))',
        'options': ['<class \'list\'>', '<class \'dict\'>', '<class \'tuple\'>', '<class \'set\'>'],
        'answer': '<class \'list\'>'
    },
    {
        'id': 2,
        'question': 'Która biblioteka jest powszechnie używana do NLP (przetwarzania języka naturalnego) w Pythonie?',
        'options': ['NumPy', 'NLTK', 'OpenCV', 'Pandas'],
        'answer': 'NLTK'
    },
    {
        'id': 3,
        'question': 'W wizji komputerowej skrót CNN oznacza:',
        'options': ['Convolutional Neural Network', 'Central Neural Node', 'Convolutional Node Network', 'Central Network Node'],
        'answer': 'Convolutional Neural Network'
    },
    {
        'id': 4,
        'question': 'Który z poniższych NIE jest podstawowym typem danych w Pythonie?',
        'options': ['set', 'array', 'tuple', 'dictionary'],
        'answer': 'array'
    },
    {
        'id': 5,
        'question': 'Krótko wyjaśnij, czym jest overfitting (przeuczenie) w uczeniu maszynowym.',
        'options': None,  # pytanie otwarte
        'answer': (
            'Overfitting to sytuacja, gdy model uczy się danych treningowych zbyt dokładnie, '
            'włącznie z szumem i wartościami odstającymi, przez co słabo generalizuje do nowych danych.'
        ),
    }
]

# =========================
# Pomocnicze: normalizacja
# =========================
def strip_accents(s: str) -> str:
    return ''.join(c for c in unicodedata.normalize('NFD', s)
                   if unicodedata.category(c) != 'Mn')

def normalize(text: str) -> str:
    text = strip_accents(text.lower().strip())
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

# ================
# Fuzzy dopasowania
# ================
def fuzzy_contains(text: str, keywords, threshold: int = 75) -> bool:
    """
    Zwraca True, jeśli którykolwiek keyword jest „wystarczająco podobny”
    do fragmentu w tekście. Używa RapidFuzz (token_set_ratio) jeśli dostępny,
    inaczej fallback: zwykłe 'in'.
    """
    text_norm = normalize(text)
    if not text_norm:
        return False

    if HAS_RAPIDFUZZ:
        # Porównujemy każde słowo-klucz do tekstu; token_set_ratio radzi sobie z kolejnością słów.
        for k in keywords:
            k_norm = normalize(k)
            if not k_norm:
                continue
            score = fuzz.token_set_ratio(k_norm, text_norm)
            if score >= threshold:
                return True
        return False
    else:
        # Prosty fallback: sprawdź czy któryś z kluczy występuje jako podciąg
        return any(normalize(k) in text_norm for k in keywords)

# ===================================
# Rubryka + bogate słowa-klucze (PL/EN)
# ===================================
OVERFITTING_RUBRIC = {
    "sedno": [
        "overfitting", "over fit", "przeuczenie", "przeucza sie",
        "uczy sie zbyt dokladnie", "uczenie sie zbyt dokladnie",
        "zbyt dokladnie uczy", "zbyt dokladne uczenie",
        "nadmierne dopasowanie", "nadmiernie dopasowuje",
        "nadmierne dopasowanie modelu", "model jest nadmiernie dopasowany",
        "nadmierne dostosowanie", "zbyt silne dopasowanie",
        "zbyt mocno dopasowany model"
    ],
    "zakres": [
        "dane treningowe", "na danych treningowych", "training data",
        "zbior treningowy", "na zbiorze treningowym",
        "danych treningowych", "na danych uczacych", "dane uczace",
        "zbior uczacy", "na zbiorze uczacym", "danych uczacych"
    ],
    "skutek": [
        "slaba generalizacja", "zle generalizuje", "gorzej na nowych danych",
        "poor generalization", "low test performance",
        "wysoka dokladnosc na treningowych niska na testowych",
        "dziala dobrze na treningowych a slabo na testowych"
    ],
    "powod_opc": [
        "szum", "noise", "wartosci odstajace", "outliers",
        "zapamietuje szum", "memorization", "zapamietywanie danych"
    ]
}

def score_open_overfitting(user_answer: str) -> float:
    """
    Zwraca punktację 0..1 dla odpowiedzi otwartej o overfittingu.
    Zaliczenie: sedno + (zakres lub skutek). Bonus za 'powod_opc'.
    Fuzzy matching toleruje literówki i odmiany.
    """
    text = user_answer or ""
    hit_sedno  = fuzzy_contains(text, OVERFITTING_RUBRIC["sedno"], threshold=75)
    hit_zakres = fuzzy_contains(text, OVERFITTING_RUBRIC["zakres"], threshold=75)
    hit_skutek = fuzzy_contains(text, OVERFITTING_RUBRIC["skutek"], threshold=75)
    hit_powod  = fuzzy_contains(text, OVERFITTING_RUBRIC["powod_opc"], threshold=75)

    base_ok = hit_sedno and (hit_zakres or hit_skutek)
    if not base_ok:
        # Minimalna tolerancja: jeśli ktoś sensownie opisze „uczy sie zbyt dokladnie”
        # bez wskazania skutku/zakresu, przyznaj 0.6 (może dać 1 pkt przy progu 0.6).
        if hit_sedno:
            return 0.6
        return 0.0

    # Pełna odpowiedź
    score = 0.88
    if hit_zakres and hit_skutek:
        score = 1.0
    if hit_powod and score < 1.0:
        score = min(1.0, score + 0.12)  # lekki bonus za „szum/outliery”
    return score

# =========================
# Liczenie wyniku całego quizu
# =========================
def calculate_score(answers):
    score = 0
    for q in quiz_questions:
        qid = str(q['id'])
        user_answer = (answers.get(qid, '') or '').strip()
        correct_answer = q['answer'].strip()

        if q['options']:  # pytanie zamknięte
            # Dla zamkniętych zostawiamy precyzyjne porównanie
            if user_answer == correct_answer:
                score += 1
        else:
            # pytanie otwarte – fuzzy scoring
            open_score = score_open_overfitting(user_answer)
            # Próg zaliczenia 1 punktu (możesz podnieść/obniżyć):
            if open_score >= 0.6:
                score += 1
    return score

# ===========
# ROUTES
# ===========
@app.route('/')
def home():
    najwyzszy_wynik = None
    username = session.get('username')
    if username:
        try:
            najwyzszy_wynik = db.session.query(func.max(Result.score))\
                                        .filter_by(username=username).scalar()
        except Exception:
            najwyzszy_wynik = None
    return render_template('home.html', highest_score=najwyzszy_wynik)

@app.route('/quiz', methods=['GET', 'POST'])
def quiz():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        if not username:
            error = "Podaj swoje imię/nick, aby rozpocząć quiz."
            return render_template('quiz.html', questions=quiz_questions, error=error)
        session['username'] = username
        return redirect(url_for('take_quiz'))
    return render_template('quiz_start.html')

@app.route('/take_quiz')
def take_quiz():
    username = session.get('username')
    if not username:
        return redirect(url_for('quiz'))
    najwyzszy_wynik = db.session.query(func.max(Result.score)).filter_by(username=username).scalar()
    return render_template('quiz.html', questions=quiz_questions, username=username, highest_score=najwyzszy_wynik)

@app.route('/submit', methods=['POST'])
def submit():
    username = session.get('username')
    if not username:
        return redirect(url_for('quiz'))

    # Zbieramy odpowiedzi
    answers = {}
    for q in quiz_questions:
        qid = str(q['id'])
        answers[qid] = request.form.get(qid, '').strip()

    # Liczymy wynik
    score = calculate_score(answers)

    # Zapis do bazy
    result = Result(username=username, score=score)
    db.session.add(result)
    db.session.commit()

    # Najwyższy wynik tego użytkownika
    najwyzszy_wynik = db.session.query(func.max(Result.score)).filter_by(username=username).scalar()

    # Poprawne odpowiedzi (do podglądu)
    correct_answers = {str(q['id']): q['answer'] for q in quiz_questions}

    return render_template(
        'result.html',
        username=username,
        score=score,
        highest_score=najwyzszy_wynik,
        answers=answers,
        correct_answers=correct_answers,
        questions=quiz_questions
    )

# Globalny kontekst: najwyższy wynik w prawym górnym rogu
@app.context_processor
def inject_highest_score():
    username = session.get('username')
    najwyzszy_wynik = None
    if username:
        najwyzszy_wynik = db.session.query(func.max(Result.score)).filter_by(username=username).scalar()
    return dict(global_highest_score=najwyzszy_wynik, has_rapidfuzz=HAS_RAPIDFUZZ)

# Start
if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True)
