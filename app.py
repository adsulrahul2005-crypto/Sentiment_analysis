import os
import pickle

from flask import Flask, render_template_string, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Load model + vectorizer once, when the server starts
# ---------------------------------------------------------------------------
with open(os.path.join(BASE_DIR, "sentiment.pkl"), "rb") as f:
    model = pickle.load(f)

with open(os.path.join(BASE_DIR, "vectorizer.pkl"), "rb") as f:
    vectorizer = pickle.load(f)

CLASSES = [str(c).lower() for c in model.classes_]  # ['negative', 'positive']
MAX_CHARS = 2000


def analyze(text: str) -> dict:
    """Return label, confidence score and per-class probabilities."""
    features = vectorizer.transform([text])

    # None of the words are in the model's vocabulary (gibberish, symbols,
    # non-English text...). The model would just return its default guess.
    if features.nnz == 0:
        return None

    probs = model.predict_proba(features)[0]
    scores = {cls: round(float(p) * 100, 1) for cls, p in zip(CLASSES, probs)}
    label = max(scores, key=scores.get)
    return {
        "label": label,
        "confidence": scores[label],
        "positive": scores.get("positive", 0.0),
        "negative": scores.get("negative", 0.0),
    }


# ---------------------------------------------------------------------------
# HTML (kept inside app.py as requested)
# ---------------------------------------------------------------------------
HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Review Sentiment Analyzer</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
  <style>
    :root {
      --pos: #16a34a;
      --pos-soft: #dcfce7;
      --neg: #dc2626;
      --neg-soft: #fee2e2;
      --ink: #0f172a;
      --muted: #64748b;
      --line: #e2e8f0;
      --brand: #6366f1;
      --brand-2: #8b5cf6;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif;
      min-height: 100vh;
      color: var(--ink);
      background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #db2777 100%);
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 32px 16px;
    }
    .card {
      width: 100%;
      max-width: 680px;
      background: #fff;
      border-radius: 24px;
      box-shadow: 0 25px 60px rgba(15, 23, 42, .35);
      overflow: hidden;
    }
    .header {
      padding: 36px 36px 28px;
      text-align: center;
      background: linear-gradient(180deg, #f5f3ff 0%, #fff 100%);
    }
    .logo {
      width: 64px; height: 64px;
      margin: 0 auto 16px;
      border-radius: 18px;
      background: linear-gradient(135deg, var(--brand), var(--brand-2));
      display: grid; place-items: center;
      font-size: 32px;
      box-shadow: 0 10px 25px rgba(99, 102, 241, .4);
    }
    h1 { font-size: 28px; font-weight: 800; letter-spacing: -.5px; }
    .subtitle { margin-top: 8px; color: var(--muted); font-size: 15px; line-height: 1.5; }

    .body { padding: 8px 36px 36px; }
    label { display: block; font-weight: 600; font-size: 14px; margin-bottom: 8px; }
    textarea {
      width: 100%;
      min-height: 150px;
      resize: vertical;
      padding: 16px;
      border: 2px solid var(--line);
      border-radius: 14px;
      font: inherit;
      font-size: 15px;
      line-height: 1.55;
      color: var(--ink);
      transition: border-color .2s, box-shadow .2s;
    }
    textarea:focus {
      outline: none;
      border-color: var(--brand);
      box-shadow: 0 0 0 4px rgba(99, 102, 241, .15);
    }
    .meta { display: flex; justify-content: space-between; margin-top: 6px; font-size: 12px; color: var(--muted); }

    .samples { margin-top: 14px; display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    .samples span { font-size: 12px; color: var(--muted); font-weight: 600; }
    .chip {
      border: 1px solid var(--line);
      background: #f8fafc;
      color: #334155;
      font: inherit;
      font-size: 12px;
      padding: 6px 12px;
      border-radius: 999px;
      cursor: pointer;
      transition: all .15s;
    }
    .chip:hover { background: #eef2ff; border-color: var(--brand); color: var(--brand); }

    .btn {
      width: 100%;
      margin-top: 20px;
      padding: 15px;
      border: 0;
      border-radius: 14px;
      font: inherit;
      font-size: 16px;
      font-weight: 700;
      color: #fff;
      cursor: pointer;
      background: linear-gradient(135deg, var(--brand), var(--brand-2));
      box-shadow: 0 10px 25px rgba(99, 102, 241, .35);
      transition: transform .15s, box-shadow .15s;
    }
    .btn:hover { transform: translateY(-2px); box-shadow: 0 14px 30px rgba(99, 102, 241, .45); }
    .btn:active { transform: translateY(0); }

    .error {
      margin-top: 16px;
      padding: 12px 16px;
      border-radius: 12px;
      background: var(--neg-soft);
      color: #991b1b;
      font-size: 14px;
      font-weight: 500;
    }

    /* ---------- Result ---------- */
    .result {
      margin-top: 28px;
      padding: 28px;
      border-radius: 18px;
      text-align: center;
      animation: pop .45s ease;
    }
    .result.positive { background: var(--pos-soft); border: 1px solid #86efac; }
    .result.negative { background: var(--neg-soft); border: 1px solid #fca5a5; }
    @keyframes pop { from { opacity: 0; transform: translateY(12px) scale(.98); } to { opacity: 1; transform: none; } }

    .emoji { font-size: 56px; line-height: 1; }
    .label {
      margin-top: 10px;
      font-size: 13px;
      font-weight: 700;
      letter-spacing: 2px;
      text-transform: uppercase;
      color: var(--muted);
    }
    .verdict { font-size: 34px; font-weight: 800; letter-spacing: -.5px; margin-top: 2px; }
    .positive .verdict { color: var(--pos); }
    .negative .verdict { color: var(--neg); }

    .score { margin-top: 18px; font-size: 14px; color: var(--muted); font-weight: 500; }
    .score b { display: block; font-size: 44px; line-height: 1.1; color: var(--ink); font-weight: 800; }

    .bars { margin-top: 26px; text-align: left; }
    .bar-row { margin-bottom: 14px; }
    .bar-head { display: flex; justify-content: space-between; font-size: 13px; font-weight: 600; margin-bottom: 6px; }
    .track { height: 12px; background: rgba(15, 23, 42, .08); border-radius: 999px; overflow: hidden; }
    .fill { height: 100%; width: 0; border-radius: 999px; animation: grow 1s ease forwards; }
    .fill.pos { background: linear-gradient(90deg, #22c55e, #16a34a); }
    .fill.neg { background: linear-gradient(90deg, #f87171, #dc2626); }
    @keyframes grow { to { width: var(--w); } }

    .quote {
      margin-top: 22px;
      padding: 14px 16px;
      background: rgba(255, 255, 255, .7);
      border-radius: 12px;
      font-size: 14px;
      color: #475569;
      text-align: left;
      font-style: italic;
      word-break: break-word;
    }
    .footer { text-align: center; padding: 0 36px 28px; font-size: 12px; color: var(--muted); }

    @media (max-width: 520px) {
      .header { padding: 28px 20px 20px; }
      .body { padding: 8px 20px 28px; }
      h1 { font-size: 23px; }
      .verdict { font-size: 28px; }
    }
  </style>
</head>
<body>
  <main class="card">
    <section class="header">
      <div class="logo">💬</div>
      <h1>Review Sentiment Analyzer</h1>
      <p class="subtitle">Paste any customer review and instantly find out whether it sounds positive or negative.</p>
    </section>

    <section class="body">
      <form method="POST" action="/" id="form">
        <label for="review">Your review</label>
        <textarea id="review" name="review" maxlength="{{ max_chars }}"
                  placeholder="e.g. The product quality is fantastic and delivery was super fast!"
                  required>{{ review or '' }}</textarea>
        <div class="meta">
          <span>Tip: longer, more descriptive reviews give more reliable scores.</span>
          <span><span id="count">0</span> / {{ max_chars }}</span>
        </div>

        <div class="samples">
          <span>Try:</span>
          <button type="button" class="chip" data-text="Absolutely loved it! Great quality, fast delivery and worth every penny.">😍 Positive sample</button>
          <button type="button" class="chip" data-text="Terrible experience. The product broke in two days and customer support was useless.">😡 Negative sample</button>
        </div>

        <button type="submit" class="btn" id="btn">Analyze Sentiment</button>
      </form>

      {% if error %}
        <div class="error">⚠️ {{ error }}</div>
      {% endif %}

      {% if result %}
        <div class="result {{ result.label }}">
          <div class="emoji">{{ '😊' if result.label == 'positive' else '😞' }}</div>
          <div class="label">Detected sentiment</div>
          <div class="verdict">{{ result.label | capitalize }}</div>

          <div class="score">
            Confidence score
            <b>{{ result.confidence }}%</b>
          </div>

          <div class="bars">
            <div class="bar-row">
              <div class="bar-head"><span>👍 Positive</span><span>{{ result.positive }}%</span></div>
              <div class="track"><div class="fill pos" style="--w: {{ result.positive }}%"></div></div>
            </div>
            <div class="bar-row">
              <div class="bar-head"><span>👎 Negative</span><span>{{ result.negative }}%</span></div>
              <div class="track"><div class="fill neg" style="--w: {{ result.negative }}%"></div></div>
            </div>
          </div>

          <div class="quote">“{{ review }}”</div>
        </div>
      {% endif %}
    </section>

    <div class="footer">Powered by TF-IDF + Multinomial Naive Bayes · Built with Flask</div>
  </main>

  <script>
    const ta = document.getElementById('review');
    const count = document.getElementById('count');
    const update = () => count.textContent = ta.value.length;
    ta.addEventListener('input', update);
    update();

    document.querySelectorAll('.chip').forEach(chip => {
      chip.addEventListener('click', () => {
        ta.value = chip.dataset.text;
        update();
        ta.focus();
      });
    });

    const btn = document.getElementById('btn');
    document.getElementById('form').addEventListener('submit', () => {
      btn.textContent = 'Analyzing…';
      btn.style.opacity = .8;
    });
    // Browser back button restores the page from cache; reset the button
    window.addEventListener('pageshow', () => {
      btn.textContent = 'Analyze Sentiment';
      btn.style.opacity = 1;
    });

    {% if result %}
    document.querySelector('.result').scrollIntoView({ behavior: 'smooth', block: 'center' });
    {% endif %}
  </script>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    result, error, review = None, None, ""

    if request.method == "POST":
        # Browsers submit line breaks as \r\n (2 chars) but count them as 1 in
        # maxlength, so normalise before checking the length.
        review = (request.form.get("review") or "").replace("\r\n", "\n").strip()
        if not review:
            error = "Please enter a review before analyzing."
        elif len(review) > MAX_CHARS:
            error = f"Review is too long. Please keep it under {MAX_CHARS} characters."
        else:
            try:
                result = analyze(review)
                if result is None:
                    error = (
                        "I couldn't recognise any words from my vocabulary in that text. "
                        "Please write a more descriptive review in English."
                    )
            except Exception:  # keep the page alive on unexpected errors
                app.logger.exception("Prediction failed")
                error = "Something went wrong while analyzing your review. Please try again."

    return render_template_string(
        HTML, result=result, error=error, review=review, max_chars=MAX_CHARS
    )


@app.route("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
