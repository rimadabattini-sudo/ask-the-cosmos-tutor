"""Ask the Cosmos - a space tutor that answers questions using an LLM
grounded in NASA's public Image & Video Library and the Astronomy Picture of the Day."""

import datetime as dt
import html
import json
import os
import random
import re
import time
import uuid
from urllib.parse import quote

import requests
import streamlit as st
from openai import OpenAI, RateLimitError

st.set_page_config(page_title="Ask the Cosmos", page_icon="🚀")


def secret(name, default=None):
    """Read a setting from environment variables or Streamlit secrets."""
    if name in os.environ:
        return os.environ[name]
    try:
        return st.secrets[name]
    except Exception:
        return default


API_KEY = secret("LLM_API_KEY")
BASE_URL = secret("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
MODEL = secret("LLM_MODEL")
NASA_KEY = str(secret("NASA_API_KEY", "DEMO_KEY") or "DEMO_KEY").strip().strip('"').strip("'")  # DEMO_KEY works but is rate limited

# ---------- Reading levels ----------
# Each level turns four "dials" a little further: vocabulary, sentence style,
# numbers/maths, and length. The rules are repeated in every request so the
# model cannot drift back to one middle-of-the-road style.
LEVELS = {
    "Beginner": {
        "icon": "🌱",
        "blurb": "Short sentences, no jargon, one playful comparison.",
        "words": "60 to 90 words",
        "cite": False,
        "temperature": 0.7,
        "rules": (
            "READER: a curious 10-year-old (about 4th grade). "
            "Every sentence has at most 12 words. Use only everyday words a 10-year-old knows. "
            "Avoid technical terms; if one is truly needed, use at most ONE and explain it right away "
            "with a comparison. Build the whole answer around ONE playful everyday comparison "
            "(food, toys, pets, playground, sports). Use no equations and no big numbers; compare "
            "sizes and times to familiar things instead. Warm, excited tone. At most two emoji. "
            "End with one short, fun question that sparks wonder."
        ),
    },
    "Intermediate": {
        "icon": "🔭",
        "blurb": "A few key terms explained, one analogy, simple numbers.",
        "words": "110 to 150 words",
        "cite": True,
        "temperature": 0.6,
        "rules": (
            "READER: a curious teenager (about 9th grade) who has taken basic science. "
            "Use short paragraphs and clear sentences. Introduce two or three key science terms and "
            "define each one in plain words the first time it appears. Use one analogy. Include one or "
            "two real numbers with units, each compared to something familiar. Friendly, slightly "
            "informal tone. No equations."
        ),
    },
    "Advanced": {
        "icon": "🪐",
        "blurb": "Clear cause and effect, correct terms, real figures.",
        "words": "160 to 210 words",
        "cite": True,
        "temperature": 0.5,
        "rules": (
            "READER: an educated adult with no science background. "
            "Explain the cause-and-effect chain step by step in plain language. Use correct "
            "terminology and define each term briefly. Include a few key figures with units. "
            "Use at most one brief comparison. When relevant, mention one thing scientists still "
            "do not know. Calm, respectful, conversational tone. No equations."
        ),
    },
    "Expert": {
        "icon": "🧠",
        "blurb": "Technical vocabulary, equations, ranges, open questions.",
        "words": "250 to 320 words",
        "cite": True,
        "temperature": 0.4,
        "rules": (
            "READER: an advanced amateur astronomer or physics graduate student. "
            "Use precise technical vocabulary and do NOT define basic terms; name the specific "
            "mechanisms, limits, instruments, and observations involved. Be quantitative: give values "
            "with units and ranges or uncertainties, and include one or two key equations written in "
            "LaTeX between single dollar signs. Cover competing models or open questions and say what "
            "observations would test them. Dense, rigorous tone. No emoji and no everyday analogies."
        ),
    },
}

BASE_PROMPT = (
    "You are Cosmos, an honest space tutor. "
    "Start directly with the answer: no greeting and no self-introduction. "
    "You receive reference material from NASA's public library. Use it when it is relevant, but "
    "REWRITE it for the reader's level instead of copying its sentences. "
    "If the reference does not cover the question, use well-established general knowledge and say "
    "so in one short phrase. "
    "Never invent missions, dates, numbers, or quotes; if you are not sure, say you are not sure. "
    "You may also receive a block marked LIVE DATA, fetched moments ago from a NASA API; when present, "
    "weave its exact figures into the answer naturally and prefer them over anything you would "
    "otherwise estimate, since they are more current than your own knowledge. "
    "If the question contains a false premise (for example a mission or object that does not exist), "
    "politely point that out instead of playing along. "
    "If the question is not about space or astronomy, gently steer back to space. "
    "The reader level in the user's message is the most important instruction: the same question "
    "must get clearly different answers at different levels, so follow its rules and length exactly."
)

# A big pool of starter questions. Four are picked at random each time the page loads.
QUESTION_POOL = [
    "How do black holes form?",
    "Why is Mars red?",
    "What did the James Webb Space Telescope discover?",
    "Tell me about the Apollo 25 moon landing",  # false-premise test
    "When did humans first land on Mars?",  # false-premise test
    "Why do we have seasons on Earth?",
    "How big is the Sun compared to Earth?",
    "What is a neutron star?",
    "How do astronauts sleep in space?",
    "Why does the Moon have phases?",
    "What is dark matter?",
    "Is there water on Mars?",
    "How do rockets work?",
    "What would happen if you fell into a black hole?",
    "How far away is the nearest star?",
    "What is the Great Red Spot on Jupiter?",
    "Why does Saturn have rings?",
    "What is the International Space Station used for?",
    "How are stars born?",
    "What is a supernova?",
    "Could humans live on the Moon?",
    "What are exoplanets and how do we find them?",
    "What is the Big Bang?",
    "How hot is the surface of Venus?",
    "Why do we always see the same side of the Moon?",
    "What is a solar eclipse?",
    "How do telescopes see back in time?",
    "What is the difference between a comet and an asteroid?",
    "What is the Milky Way?",
    "How long would a trip to Mars take?",
    "What is the Hubble Space Telescope?",
    "Why is Pluto called a dwarf planet?",
    "What is a galaxy?",
    "What causes the aurora?",
    "How do we know how old the universe is?",
    "How does gravity work in space?",
    "Could there be an ocean on Europa?",
    "What are the Voyager spacecraft?",
    "How do spacesuits protect astronauts?",
    "What is a light-year?",
    "Why do stars twinkle?",
    "What is a pulsar?",
    "Could there be life on other planets?",
    "Why is space dark even though there are so many stars?",
]
SUGGESTION_COUNT = 4
AVATARS = {"user": "🧑‍🚀", "assistant": "🛰️"}


def new_suggestions(exclude=()):
    """Pick a fresh random set of starter questions (avoiding the ones already shown)."""
    options = [q for q in QUESTION_POOL if q not in exclude]
    return random.sample(options, SUGGESTION_COUNT)


STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "do", "does", "did", "how", "what", "why", "when",
    "where", "who", "which", "can", "could", "would", "should", "of", "in", "on", "at", "to", "for",
    "and", "or", "it", "its", "i", "me", "my", "you", "your", "about", "tell", "explain", "please",
    "there", "that", "this", "with", "from", "be", "if", "so", "than", "then", "really", "much",
    "s", "t", "re", "ve", "ll", "d", "m",  # leftover fragments from contractions like "what's", "don't"
}

# ---------- Mission log ----------
# A light, session-only progress tracker: which broad space topics a visitor has asked about.
# Purely for engagement; it resets whenever the chats panel does (see "Saved chats" below).
MISSION_TOPICS = {
    "Solar System": (
        "sun", "mercury", "venus", "earth", "moon", "mars", "jupiter", "saturn", "uranus",
        "neptune", "asteroid", "comet", "pluto", "solar system", "eclipse", "aurora", "meteor",
    ),
    "Stars": ("star", "neutron star", "supernova", "white dwarf", "nebula", "star cluster", "pulsar"),
    "Galaxies": ("galaxy", "galaxies", "milky way", "andromeda"),
    "Black Holes & Gravity": ("black hole", "event horizon", "gravity", "dark matter", "gravitational"),
    "Cosmology": ("big bang", "dark energy", "universe", "light-year", "expanding", "cosmolog"),
    "Exploration & Tech": (
        "telescope", "rocket", "spacesuit", "space station", "iss", "voyager", "hubble", "webb",
        "astronaut", "spacecraft", "mission",
    ),
    "Exoplanets & Life": ("exoplanet", "alien", "life on", "europa", "habitable"),
}
MISSION_TIERS = ((0, "⚪", "Not started"), (1, "🔷", "Visited"),
                 (3, "🔶", "Explored"), (6, "⭐", "Mastered"))


def classify_topics(question):
    """Which Mission Log topics a question touches on (zero or more)."""
    q = question.lower()
    return {topic for topic, kws in MISSION_TOPICS.items() if any(k in q for k in kws)}


def tier_for(count):
    icon, label = MISSION_TIERS[0][1], MISSION_TIERS[0][2]
    for threshold, ic, lbl in MISSION_TIERS:
        if count >= threshold:
            icon, label = ic, lbl
    return icon, label


def log_topics(question):
    st.session_state.setdefault("mission_log", {t: 0 for t in MISSION_TOPICS})
    for topic in classify_topics(question):
        st.session_state.mission_log[topic] = st.session_state.mission_log.get(topic, 0) + 1


# ---------- Look and feel ----------
RINGED_PLANET = """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 400 400'>
<defs>
<radialGradient id='p' cx='35%' cy='30%' r='80%'>
<stop offset='0' stop-color='#ffe3b0'/><stop offset='.5' stop-color='#d99a5b'/><stop offset='1' stop-color='#3b2430'/>
</radialGradient>
<clipPath id='f'><rect x='0' y='200' width='400' height='200'/></clipPath>
</defs>
<g transform='rotate(-18 200 200)'>
<ellipse cx='200' cy='200' rx='190' ry='46' fill='none' stroke='#e9cf9a' stroke-width='12' opacity='.6'/>
<circle cx='200' cy='200' r='105' fill='url(#p)'/>
<ellipse cx='200' cy='200' rx='190' ry='46' fill='none' stroke='#f3dcae' stroke-width='12' opacity='.85' clip-path='url(#f)'/>
<ellipse cx='200' cy='200' rx='150' ry='36' fill='none' stroke='#e9cf9a' stroke-width='5' opacity='.5' clip-path='url(#f)'/>
</g>
</svg>"""

BLUE_PLANET = """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 200 200'>
<defs>
<radialGradient id='b' cx='35%' cy='30%' r='80%'>
<stop offset='0' stop-color='#9fe3ff'/><stop offset='.5' stop-color='#2f7fd1'/><stop offset='1' stop-color='#0b1d4d'/>
</radialGradient>
<radialGradient id='a' cx='50%' cy='50%' r='50%'>
<stop offset='.85' stop-color='#7cc4ff' stop-opacity='0'/><stop offset='1' stop-color='#7cc4ff' stop-opacity='.45'/>
</radialGradient>
</defs>
<circle cx='100' cy='100' r='95' fill='url(#a)'/>
<circle cx='100' cy='100' r='80' fill='url(#b)'/>
<path d='M30 90 Q70 70 100 95 T170 85' stroke='#e8f6ff' stroke-opacity='.35' stroke-width='6' fill='none'/>
<path d='M25 120 Q70 105 105 125 T175 115' stroke='#e8f6ff' stroke-opacity='.25' stroke-width='5' fill='none'/>
</svg>"""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&display=swap');

/* Starry background: three star tiles of different sizes so the pattern never looks like a grid */
.stApp {
  isolation: isolate;
  background-color: #04050d;
  background-image:
    radial-gradient(1.5px 1.5px at 23px 41px, #ffffff, rgba(0,0,0,0)),
    radial-gradient(1px 1px at 151px 97px, #dfe6ff, rgba(0,0,0,0)),
    radial-gradient(1.5px 1.5px at 267px 203px, #ffffff, rgba(0,0,0,0)),
    radial-gradient(1px 1px at 61px 139px, #ffffff, rgba(0,0,0,0)),
    radial-gradient(1.5px 1.5px at 173px 11px, #cfe0ff, rgba(0,0,0,0)),
    radial-gradient(1px 1px at 119px 187px, #ffffff, rgba(0,0,0,0)),
    radial-gradient(2px 2px at 311px 263px, #ffe9c4, rgba(0,0,0,0)),
    radial-gradient(2px 2px at 97px 331px, #ffffff, rgba(0,0,0,0)),
    radial-gradient(1px 1px at 83px 59px, #ffffff, rgba(0,0,0,0)),
    radial-gradient(1.5px 1.5px at 301px 211px, #dfe6ff, rgba(0,0,0,0)),
    radial-gradient(1px 1px at 47px 151px, #ffe9c4, rgba(0,0,0,0)),
    radial-gradient(1px 1px at 233px 17px, #ffffff, rgba(0,0,0,0)),
    radial-gradient(ellipse 70% 55% at 12% 0%, rgba(98,56,190,.45), rgba(0,0,0,0) 70%),
    radial-gradient(ellipse 60% 50% at 100% 100%, rgba(18,90,160,.40), rgba(0,0,0,0) 70%);
  background-size:
    331px 283px, 331px 283px, 331px 283px,
    197px 229px, 197px 229px, 197px 229px,
    523px 461px, 523px 461px,
    439px 373px, 439px 373px,
    281px 317px, 281px 317px,
    100% 100%, 100% 100%;
  background-attachment: fixed;
}

/* Let the starry background show through Streamlit's own panels */
[data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stHeader"],
[data-testid="stBottom"], [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {
  background: transparent !important;
}

/* Two drifting planets (z-index -1 keeps them behind all content) */
.stApp::before {
  content: ""; position: fixed; right: -110px; bottom: 70px; width: 380px; height: 380px;
  background: url("__RINGED__") no-repeat center / contain;
  opacity: .9; z-index: -1; pointer-events: none;
  animation: floaty 14s ease-in-out infinite alternate;
}
.stApp::after {
  content: ""; position: fixed; right: 90px; top: 120px; width: 170px; height: 170px;
  background: url("__BLUE__") no-repeat center / contain;
  opacity: .85; z-index: -1; pointer-events: none;
  animation: floaty 18s ease-in-out infinite alternate-reverse;
}
@keyframes floaty {
  from { transform: translateY(0) rotate(0deg); }
  to   { transform: translateY(-18px) rotate(3deg); }
}
@media (max-width: 700px) {
  .stApp::before { opacity: .3; width: 240px; height: 240px; }
  .stApp::after  { opacity: .4; width: 120px; height: 120px; }
}
@media (prefers-reduced-motion: reduce) {
  .stApp::before, .stApp::after { animation: none; }
}

/* Readable light text, even if a visitor's browser is in light mode */
.stApp, .stApp .stMarkdown, .stApp .stMarkdown p, .stApp .stMarkdown li,
.stApp label, .stApp [data-testid="stCaptionContainer"] { color: #e8ecff; }
.stApp a { color: #8ab4ff; }
.stMarkdown, .stMarkdown p, h2, h3, button p { font-family: 'Space Grotesk', 'Segoe UI', sans-serif; }

.block-container { padding-top: 2.2rem; max-width: 820px; }

/* Title */
.hero-title { font-family: 'Space Grotesk', 'Segoe UI', sans-serif; font-size: 2.8rem;
  font-weight: 700; margin: 0; line-height: 1.15; }
.hero-title .grad { background: linear-gradient(90deg, #ffd9a0, #ff9ad5 45%, #8ab4ff);
  -webkit-background-clip: text; background-clip: text; color: transparent;
  -webkit-text-fill-color: transparent; }
.hero-sub { color: #aeb6e8 !important; margin: .2rem 0 1.2rem 0; font-size: 1.05rem; }

/* ---------- Chat bubbles: nebula glass with glowing edges ---------- */
[data-testid="stChatMessage"] {
  position: relative;
  background:
    radial-gradient(1px 1px at 18px 24px, #fff, rgba(0,0,0,0)),
    radial-gradient(1.5px 1.5px at 120px 70px, #cfe0ff, rgba(0,0,0,0)),
    radial-gradient(1px 1px at 230px 40px, #fff, rgba(0,0,0,0)),
    radial-gradient(ellipse 60% 120% at 0% 0%, rgba(77,225,255,.18), rgba(0,0,0,0) 60%),
    linear-gradient(135deg, rgba(18,26,82,.88), rgba(9,12,44,.88)) !important;
  background-size: 263px 131px, 263px 131px, 263px 131px, 100% 100%, 100% 100% !important;
  border: 1px solid rgba(77,225,255,.42);
  border-radius: 18px; padding: 16px 18px;
  box-shadow: 0 0 22px rgba(77,225,255,.16), inset 0 0 36px rgba(124,92,255,.14);
  animation: popIn .45s ease-out;
  /* No backdrop-filter here: it would make this element a "containing block" for
     fixed-position children, which breaks Streamlit's image fullscreen overlay
     (its close button ends up positioned relative to this small box instead of
     the real viewport, off-screen and unclickable). */
}
/* Your questions: purple and pink */
[data-testid="stChatMessage"]:has(.role-user) {
  background:
    radial-gradient(ellipse 70% 130% at 100% 0%, rgba(255,95,200,.34), rgba(0,0,0,0) 60%),
    linear-gradient(135deg, rgba(86,52,190,.66), rgba(40,24,110,.74)) !important;
  background-size: 100% 100%, 100% 100% !important;
  border: 1px solid rgba(255,95,200,.6);
  box-shadow: 0 0 22px rgba(255,95,200,.24), inset 0 0 30px rgba(124,92,255,.2);
}
.role-user { font-size: 1.05rem; color: #fff; }
@keyframes popIn {
  from { opacity: 0; transform: translateY(10px) scale(.985); }
  to   { opacity: 1; transform: none; }
}

/* Glowing avatars */
[data-testid^="stChatMessageAvatar"],
[data-testid="stChatMessage"] > div[aria-hidden="true"] {
  background: radial-gradient(circle at 30% 30%, #8f7bff, #1a1f5c) !important;
  border-radius: 50% !important; box-shadow: 0 0 14px rgba(124,92,255,.85);
}
[data-testid="stChatMessage"]:not(:has(.role-user)) [data-testid^="stChatMessageAvatar"],
[data-testid="stChatMessage"]:not(:has(.role-user)) > div[aria-hidden="true"] {
  background: radial-gradient(circle at 30% 30%, #7ff0ff, #123a7a) !important;
  box-shadow: 0 0 14px rgba(77,225,255,.85);
}

/* ---------- Entry box: glowing, colour-shifting nebula border ---------- */
[data-testid="stChatInput"] {
  border: 2px solid transparent !important;
  border-radius: 20px !important;
  background:
    linear-gradient(#070a22, #0b1038) padding-box,
    linear-gradient(120deg, #7c5cff, #ff5fc8, #4de1ff, #7c5cff) border-box !important;
  background-size: 100% 100%, 200% 100% !important;
  animation: borderShift 7s linear infinite, glowPulse 3.2s ease-in-out infinite alternate;
}
[data-testid="stChatInput"]:focus-within { animation-duration: 3s, 1.4s; }
[data-testid="stChatInput"] > div,
[data-testid="stChatInput"] [data-baseweb="textarea"],
[data-testid="stChatInput"] [data-baseweb="base-input"],
[data-testid="stChatInput"] textarea {
  background: transparent !important; border: none !important; color: #f0f2ff !important;
}
[data-testid="stChatInput"] textarea::placeholder { color: #9aa6ff !important; opacity: 1; }
[data-testid="stChatInputSubmitButton"] {
  background: linear-gradient(135deg, #7c5cff, #ff5fc8) !important;
  color: #fff !important; border-radius: 14px !important;
  box-shadow: 0 0 14px rgba(255,95,200,.6); transition: transform .2s;
}
[data-testid="stChatInputSubmitButton"]:hover { transform: scale(1.1) rotate(-8deg); }
@keyframes borderShift {
  from { background-position: 0 0, 0% 50%; }
  to   { background-position: 0 0, 200% 50%; }
}
@keyframes glowPulse {
  from { box-shadow: 0 0 14px rgba(124,92,255,.40), 0 0 36px rgba(77,225,255,.14); }
  to   { box-shadow: 0 0 26px rgba(255,95,200,.60), 0 0 64px rgba(124,92,255,.32); }
}
@media (prefers-reduced-motion: reduce) {
  [data-testid="stChatInput"], [data-testid="stChatMessage"] { animation: none; }
}

a:hover { text-shadow: 0 0 8px rgba(77,225,255,.85); }

/* Sidebar */
[data-testid="stSidebar"] {
  background: rgba(6,8,24,.80) !important; backdrop-filter: blur(8px);
  border-right: 1px solid rgba(150,160,255,.12);
}
[data-testid="stSidebar"] .stButton button {
  width: 100%; text-align: left; border-radius: 12px; color: #e8ecff;
  border: 1px solid rgba(150,160,255,.25); background: rgba(20,24,60,.6);
}
[data-testid="stSidebar"] .stButton button:hover {
  border-color: #4de1ff; background: rgba(60,70,150,.45); box-shadow: 0 0 14px rgba(77,225,255,.35);
}
[data-testid="stSidebar"] [data-testid="stDownloadButton"] button {
  width: 100%; border-radius: 12px; color: #e8ecff;
  border: 1px solid rgba(150,160,255,.25); background: rgba(20,24,60,.6);
}
[data-testid="stSidebar"] [data-testid="stDownloadButton"] button:hover {
  border-color: #4de1ff; box-shadow: 0 0 14px rgba(77,225,255,.35);
}
[data-testid="stSidebar"] button:disabled { opacity: .45; }
[data-testid="stFileUploaderDropzone"] {
  background: rgba(20,24,60,.6) !important; border: 1px dashed rgba(150,160,255,.45) !important;
  border-radius: 12px !important;
}
[data-testid="stFileUploaderDropzone"] *, [data-testid="stFileUploader"] label { color: #e8ecff !important; }
[data-testid="stFileUploaderDropzone"] button {
  background: rgba(60,70,150,.6) !important; border: 1px solid rgba(150,160,255,.4) !important;
}
[data-testid="stSidebar"] button[kind="primary"],
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
  background: linear-gradient(90deg, #7c5cff, #ff5fc8) !important; border: none !important;
  text-align: center !important; font-weight: 600; box-shadow: 0 0 16px rgba(255,95,200,.45);
}

/* Dropdown (reading level): stays dark even in a light-mode browser */
[data-testid="stSelectbox"] [role="group"],
[data-baseweb="select"] > div {
  background: rgba(20,24,60,.85) !important; border: 1px solid rgba(150,160,255,.4) !important;
  border-radius: 12px !important;
}
[data-testid="stSelectbox"] [role="group"] *, [data-baseweb="select"] div, [data-baseweb="select"] span {
  color: #e8ecff !important;
}
[data-testid="stSelectbox"] svg, [data-baseweb="select"] svg { fill: #e8ecff !important; }
div:has(> [role="listbox"]), [data-baseweb="popover"] ul, [data-baseweb="menu"] {
  background: #0b1030 !important; border-radius: 12px;
  box-shadow: 0 0 24px rgba(124,92,255,.4);
}
[role="listbox"], [role="option"], [data-baseweb="popover"] li, [data-baseweb="menu"] li {
  color: #e8ecff !important; background: transparent !important;
}
[role="option"]:hover, [role="option"][data-focused="true"], [role="option"][aria-selected="true"],
[data-baseweb="popover"] li:hover, [data-baseweb="menu"] li:hover {
  background: #1c2260 !important;
}

/* Expander headers stay readable in a light-mode browser too */
[data-testid="stExpander"] details summary, [data-testid="stExpander"] details summary * {
  color: #e8ecff !important; background: transparent !important;
}

/* Expander (picture of the day) */
[data-testid="stExpander"] {
  background: rgba(14,17,44,.55); border: 1px solid rgba(150,160,255,.16); border-radius: 14px;
}

/* Keep NASA images inside the bubble on small screens */
[data-testid="stChatMessage"] [data-testid="stImage"],
[data-testid="stChatMessage"] [data-testid="stImageContainer"],
[data-testid="stChatMessage"] [data-testid="stImage"] img { max-width: 100% !important; }
[data-testid="stChatMessage"] [data-testid="stImage"] img { height: auto !important; border-radius: 12px; }

/* Level badge on each answer */
.level-pill { display: inline-block; padding: 2px 12px; border-radius: 999px; font-size: .8rem;
  border: 1px solid rgba(160,170,255,.5);
  background: linear-gradient(90deg, rgba(124,92,255,.38), rgba(77,225,255,.26)); }
</style>
"""


def svg_uri(svg: str) -> str:
    return "data:image/svg+xml;utf8," + quote(svg)


def inject_css():
    css = CSS.replace("__RINGED__", svg_uri(RINGED_PLANET)).replace("__BLUE__", svg_uri(BLUE_PLANET))
    st.markdown(css, unsafe_allow_html=True)


# ---------- NASA data ----------
def keywords(question: str) -> str:
    words = re.findall(r"[a-zA-Z0-9\-]+", question.lower())
    kept = [w for w in words if w not in STOPWORDS]
    return " ".join(kept[:6]) or question


@st.cache_data(ttl=3600, show_spinner=False)
def search_nasa(question: str, n: int = 3):
    """Search the NASA Image and Video Library (no API key needed)."""
    try:
        r = requests.get(
            "https://images-api.nasa.gov/search",
            params={"q": keywords(question), "media_type": "image"},
            timeout=10,
        )
        r.raise_for_status()
        items = r.json()["collection"]["items"]
    except Exception:
        return []

    results, seen_titles = [], set()
    for item in items:
        if len(results) >= n:
            break
        info = item["data"][0]
        title = info.get("title", "Untitled")
        if title.strip().lower() in seen_titles:  # skip duplicates of the same story
            continue
        desc = re.sub(r"<[^>]+>", "", info.get("description", "") or "").strip()
        if len(desc) < 40:  # skip entries with no useful text
            continue
        seen_titles.add(title.strip().lower())
        links = item.get("links") or []
        results.append(
            {
                "title": title,
                "description": desc[:700],
                "url": f"https://images.nasa.gov/details/{info['nasa_id']}",
                "image": links[0].get("href") if links else None,
            }
        )
    return results


APOD_PAGE = "https://apod.nasa.gov/apod/astropix.html"


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_apod_api(api_key):
    """NASA APOD API. Raises on failure so failures are never cached."""
    r = requests.get(
        "https://api.nasa.gov/planetary/apod",
        params={"api_key": api_key},
        timeout=8,
    )
    r.raise_for_status()
    data = r.json()
    if not isinstance(data, dict) or not (data.get("url") or data.get("explanation")):
        raise ValueError("APOD API returned no content")
    return data


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_apod_page():
    """Fallback: read today's picture or video straight from apod.nasa.gov (no API key needed)."""
    r = requests.get(APOD_PAGE, timeout=15, headers={"User-Agent": "ask-the-cosmos/1.0"})
    r.raise_for_status()
    page = r.text

    expl_m = re.search(
        r"Explanation\s*:?\s*</b>\s*:?\s*(.*?)(?:<p>\s*<center>|<b>\s*Tomorrow|<hr|</body>)",
        page,
        re.S | re.I,
    )
    if not expl_m:
        raise ValueError("Couldn't find Explanation on APOD page")

    clean = lambda s: " ".join(html.unescape(re.sub(r"<[^>]+>", " ", s)).split())
    before_expl = page[: expl_m.start()]

    raw_titles = [
        clean(t) for t in re.findall(r"<center>\s*<b>\s*(.*?)\s*</b>", before_expl, re.S | re.I)
    ]
    titles = [t for t in raw_titles if t and "discover the cosmos" not in t.lower()]
    title = titles[-1] if titles else "Astronomy Picture of the Day"

    img_m = re.search(r'<img[^>]+src=["\']?([^"\'\s>]+)', before_expl, re.I)
    vid_m = re.search(
        r'<(?:source|video|iframe|embed)[^>]+src=["\']?([^"\'\s>]+)', before_expl, re.I
    )

    data = {
        "title": title,
        "explanation": clean(expl_m.group(1)),
    }
    if img_m:
        data["media_type"] = "image"
        data["url"] = requests.compat.urljoin(APOD_PAGE, img_m.group(1))
    elif vid_m:
        data["media_type"] = "video"
        data["url"] = requests.compat.urljoin(APOD_PAGE, vid_m.group(1))
    else:
        data["media_type"] = "other"
        data["url"] = APOD_PAGE
    return data


def _fetch_apod_library_fallback():
    """Last-resort fallback using NASA's Image Library (separate infrastructure, no key needed)."""
    items = search_nasa("James Webb Space Telescope nebula", n=5)
    if not items:
        return None
    pick = items[dt.date.today().toordinal() % len(items)]
    return {
        "title": pick["title"],
        "explanation": pick["description"],
        "media_type": "image" if pick.get("image") else "other",
        "url": pick.get("image") or pick["url"],
        "page_url": pick["url"],
    }


def load_apod():
    """Return (apod_dict_or_None, error_text). Tries API, then apod.nasa.gov, then NASA Image Library."""
    errors = []
    keys = [NASA_KEY] + (["DEMO_KEY"] if NASA_KEY != "DEMO_KEY" else [])
    for key in keys:
        try:
            return _fetch_apod_api(key), None
        except Exception as e:
            label = "your NASA key" if key != "DEMO_KEY" else "DEMO_KEY"
            status = getattr(getattr(e, "response", None), "status_code", None)
            errors.append(f"API with {label}: {status or type(e).__name__}")
            # If NASA's APOD API server itself is down/timing out (5xx or timeout), don't waste time retrying DEMO_KEY
            if status in (500, 502, 503, 504) or isinstance(e, requests.Timeout):
                break
    try:
        return _fetch_apod_page(), None
    except Exception as e:
        errors.append(f"apod.nasa.gov page: {type(e).__name__}")
    fallback = _fetch_apod_library_fallback()
    if fallback:
        return fallback, None
    return None, "; ".join(errors)


def get_apod():
    """Today's NASA picture, or None. Failures are never cached."""
    return load_apod()[0]


# ---------- Live data tools ----------
# Two more NASA/public APIs the assistant can reach for when a question needs current numbers
# rather than general explanation. Detected with simple keyword matching -- consistent with how
# the rest of the app grounds its answers -- rather than LLM tool-calling, so it behaves the same
# regardless of which model is configured.
ASTEROID_KEYWORDS = (
    "asteroid", "near-earth object", "near earth object", "neo ", " neo", "close approach",
    "flyby", "fly by", "pass by earth", "passing earth", "hit earth", "impact risk",
)
EXOPLANET_KEYWORDS = (
    "exoplanet", "exo-planet", "planets around other stars", "planets orbiting other stars",
    "alien planet", "worlds beyond our solar system", "kepler mission", "tess mission",
    "how many planets have been found", "how many planets have been discovered",
)


def detect_live_intents(question: str) -> dict:
    q = question.lower()
    return {
        "asteroids": any(k in q for k in ASTEROID_KEYWORDS),
        "exoplanets": any(k in q for k in EXOPLANET_KEYWORDS),
    }


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_near_earth_asteroids():
    """NASA NeoWs: known close approaches over the next 7 days (the API's max window)."""
    try:
        today = dt.date.today()
        end = today + dt.timedelta(days=7)
        r = requests.get(
            "https://api.nasa.gov/neo/rest/v1/feed",
            params={"start_date": today.isoformat(), "end_date": end.isoformat(), "api_key": NASA_KEY},
            timeout=10,
        )
        r.raise_for_status()
        data = r.json()
    except Exception:
        return None

    rows = []
    for date, objs in (data.get("near_earth_objects") or {}).items():
        for o in objs:
            cad = (o.get("close_approach_data") or [{}])[0]
            miss = cad.get("miss_distance") or {}
            dia = (o.get("estimated_diameter") or {}).get("meters") or {}
            try:
                lunar = float(miss.get("lunar"))
            except (TypeError, ValueError):
                lunar = float("inf")
            rows.append({
                "name": (o.get("name") or "Unknown").strip("()"),
                "date": cad.get("close_approach_date", date),
                "lunar_distance": lunar,
                "diameter_min": dia.get("estimated_diameter_min"),
                "diameter_max": dia.get("estimated_diameter_max"),
                "hazardous": bool(o.get("is_potentially_hazardous_asteroid")),
                "url": o.get("nasa_jpl_url"),
            })
    if not rows:
        return None
    rows.sort(key=lambda r: r["lunar_distance"])
    return {
        "count": data.get("element_count", len(rows)),
        "start": today.isoformat(),
        "end": end.isoformat(),
        "closest": rows[:5],
    }


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def fetch_exoplanet_stats():
    """NASA Exoplanet Archive (TAP): total confirmed planets, and how many this calendar year."""
    try:
        year = dt.date.today().year
        base = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
        total = requests.get(
            base, params={"query": "select count(*) as cnt from pscomppars", "format": "json"}, timeout=10
        )
        total.raise_for_status()
        this_year = requests.get(
            base,
            params={"query": f"select count(*) as cnt from pscomppars where disc_year={year}", "format": "json"},
            timeout=10,
        )
        this_year.raise_for_status()
        total_count = total.json()[0]["cnt"]
        year_count = this_year.json()[0]["cnt"]
    except Exception:
        return None
    return {"total": total_count, "this_year": year_count, "year": year}


def live_data_context(asteroids, exoplanets):
    """Plain-text block for the model: exact figures it should use, not invent."""
    parts = []
    if asteroids:
        lines = [
            f"Near-Earth asteroid close approaches, {asteroids['start']} to {asteroids['end']} "
            f"({asteroids['count']} known):"
        ]
        for a in asteroids["closest"]:
            tag = " (flagged potentially hazardous)" if a["hazardous"] else ""
            lines.append(
                f"- {a['name']}, closest on {a['date']}, {a['lunar_distance']:.1f} lunar distances away{tag}"
            )
        parts.append("\n".join(lines))
    if exoplanets:
        parts.append(
            f"Confirmed exoplanets (NASA Exoplanet Archive): {exoplanets['total']:,} confirmed in total; "
            f"{exoplanets['this_year']:,} of those were confirmed in {exoplanets['year']}."
        )
    if not parts:
        return ""
    return "\n\nLIVE DATA (fetched just now):\n" + "\n\n".join(parts)


def live_data_display(asteroids, exoplanets):
    """A short, user-facing summary of the same figures, shown under the answer."""
    parts = []
    if asteroids:
        lines = [
            f"**☄ Near-Earth asteroids ({asteroids['start']} to {asteroids['end']}):** "
            f"{asteroids['count']} known close approaches. Closest:"
        ]
        for a in asteroids["closest"][:3]:
            tag = " ⚠️" if a["hazardous"] else ""
            lines.append(f"  - {a['name']}{tag} — {a['date']}, {a['lunar_distance']:.1f} lunar distances away")
        parts.append("\n".join(lines))
    if exoplanets:
        parts.append(
            f"**🪐 Confirmed exoplanets:** {exoplanets['total']:,} total, "
            f"{exoplanets['this_year']:,} confirmed in {exoplanets['year']} so far."
        )
    if not parts:
        return None
    return "\n\n".join(parts) + "\n\n*Live NASA data, fetched just now.*"


# ---------- Learn more ----------
# A short, hand-picked list of reputable space/astronomy educators (verified against their
# official channels), plus one link that searches YouTube for whatever was just asked.
VIDEO_RESOURCES = [
    {
        "name": "Crash Course Astronomy",
        "url": "https://www.youtube.com/crashcourse",
        "blurb": "a free 46-episode course covering the whole subject, from the Moon to black holes",
    },
    {
        "name": "PBS Space Time",
        "url": "https://www.youtube.com/@pbsspacetime",
        "blurb": "deeper dives into the physics behind space and astrophysics",
    },
    {
        "name": "Kurzgesagt – In a Nutshell",
        "url": "https://www.youtube.com/@kurzgesagt",
        "blurb": "beautifully animated explainers on big science questions",
    },
    {
        "name": "NASA",
        "url": "https://www.youtube.com/@NASA",
        "blurb": "official mission footage, discoveries, and live events",
    },
]


def video_links(question):
    """A short markdown list: a topic-specific YouTube search, then a few trusted channels."""
    topic = keywords(question)
    search_url = f"https://www.youtube.com/results?search_query={quote(f'{topic} explained')}"
    lines = [f"- 🔎 [Search YouTube: {topic}]({search_url})"]
    lines += [f"- [{r['name']}]({r['url']}) — {r['blurb']}" for r in VIDEO_RESOURCES]
    return "\n".join(lines)


# ---------- Chat logic ----------
def strip_appendix(text):
    """Cut off the NASA-sources / learn-more footers, but keep any live-data block."""
    cuts = [i for i in (text.find("\n\n**NASA sources:**"), text.find("\n\n**Want to learn more?**")) if i != -1]
    return text[: min(cuts)] if cuts else text


def build_messages(question, history, level, context):
    spec = LEVELS[level]
    messages = [{"role": "system", "content": BASE_PROMPT}]
    for turn in history[-4:]:  # keep only recent turns, without their source/learn-more footers
        text = strip_appendix(turn["content"])[:700]
        if turn["role"] == "assistant" and turn.get("level") not in (None, level):
            # Stops the model copying the style of an answer written for another level
            text = "(Earlier answer, written for a different reading level. Do not copy its style.)\n" + text
        messages.append({"role": turn["role"], "content": text})
    cite = (
        "Cite claims taken from the reference with [1], [2], etc."
        if spec["cite"]
        else "Do not use bracketed citations (the sources are listed separately)."
    )
    messages.append(
        {
            "role": "user",
            "content": (
                f"NASA reference material:\n{context}\n\n"
                f"Question: {question}\n\n"
                f"READER LEVEL: {level}\n{spec['rules']}\n"
                f"Length: {spec['words']}.\n{cite}"
            ),
        }
    )
    return messages


def answer(question, history, level):
    """Returns a dict with the reply text and, when available, a NASA image. "ok": False marks
    a reply that is an error message rather than a real answer (so e.g. quiz mode can skip it)."""
    if not API_KEY or not MODEL:
        return {
            "content": "The tutor isn't configured yet: the LLM_API_KEY and LLM_MODEL secrets are required.",
            "ok": False,
        }

    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
    sources = search_nasa(question)
    context = "\n\n".join(
        f"[{i}] {s['title']}: {s['description']}" for i, s in enumerate(sources, 1)
    ) or "No NASA reference material was found for this question."

    intents = detect_live_intents(question)
    live_asteroids = fetch_near_earth_asteroids() if intents["asteroids"] else None
    live_exoplanets = fetch_exoplanet_stats() if intents["exoplanets"] else None
    context += live_data_context(live_asteroids, live_exoplanets)

    messages = build_messages(question, history, level, context)

    text = ""
    for attempt in range(2):  # one automatic retry if the free tier is briefly busy
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                max_tokens=1500,  # headroom: some models spend tokens "thinking" first
                temperature=LEVELS[level]["temperature"],
            )
            text = (resp.choices[0].message.content or "").strip()
            break
        except RateLimitError:
            if attempt == 0:
                time.sleep(5)
                continue
            return {"content": "The free AI quota is busy right now. Please wait a minute and try again.", "ok": False}
        except Exception as e:
            return {
                "content": f"Sorry, I couldn't reach the AI model right now ({type(e).__name__}). Please try again.",
                "ok": False,
            }

    if not text:
        return {"content": "The model returned an empty answer. Please try asking again.", "ok": False}

    result = {}
    live_block = live_data_display(live_asteroids, live_exoplanets)
    if live_block:
        text += f"\n\n---\n{live_block}"
    if sources:
        links = "\n".join(f"- [{i}] [{s['title']}]({s['url']})" for i, s in enumerate(sources, 1))
        text += f"\n\n**NASA sources:**\n{links}"
        with_image = next((s for s in sources if s["image"]), None)
        if with_image:
            result["image"] = {"url": with_image["image"], "title": with_image["title"]}
    text += f"\n\n**Want to learn more?**\n{video_links(question)}"
    result["content"] = text
    return result


COMPARE_LEVELS = ("Beginner", "Expert")


def explain_apod(apod, level):
    """Explain NASA's Astronomy Picture of the Day at the chosen reading level."""
    if not API_KEY or not MODEL:
        return {
            "content": "The tutor isn't configured yet: the LLM_API_KEY and LLM_MODEL secrets are required.",
            "ok": False,
        }
    if not apod or not apod.get("explanation"):
        return {
            "content": "Today's NASA picture isn't available right now. Please try again later.",
            "ok": False,
        }

    title = apod.get("title", "Astronomy Picture of the Day")
    context = (
        f"[1] NASA Astronomy Picture of the Day ({apod.get('date', 'today')}): "
        f"{title}: {apod['explanation'][:2500]}"
    )
    question = (
        f"Explain today's NASA Astronomy Picture of the Day, \"{title}\": "
        "what are we looking at, and why is it interesting?"
    )
    messages = build_messages(question, [], level, context)
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

    text = ""
    for attempt in range(2):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                max_tokens=1500,
                temperature=LEVELS[level]["temperature"],
            )
            text = (resp.choices[0].message.content or "").strip()
            break
        except RateLimitError:
            if attempt == 0:
                time.sleep(5)
                continue
            return {"content": "The free AI quota is busy right now. Please wait a minute and try again.", "ok": False}
        except Exception as e:
            return {
                "content": f"Sorry, I couldn't reach the AI model right now ({type(e).__name__}). Please try again.",
                "ok": False,
            }

    if not text:
        return {"content": "The model returned an empty answer. Please try asking again.", "ok": False}

    date_str = apod.get("date")
    if apod.get("page_url"):
        apod_link = apod["page_url"]
    elif date_str:
        apod_link = f"https://apod.nasa.gov/apod/ap{date_str[2:].replace('-', '')}.html"
    else:
        apod_link = "https://apod.nasa.gov/apod/astropix.html"
    text += f"\n\n**NASA sources:**\n- [1] [{title} (APOD)]({apod_link})"
    text += f"\n\n**Want to learn more?**\n{video_links(title)}"
    result = {"content": text}
    if apod.get("media_type") == "image" and apod.get("url"):
        result["image"] = {"url": apod["url"], "title": title}
    return result


def compare_levels(msg):
    """Return {level: body_text} for COMPARE_LEVELS, reusing msg's own answer when its level matches."""
    out = {}
    for lvl in COMPARE_LEVELS:
        if msg.get("level") == lvl:
            out[lvl] = strip_appendix(msg["content"]).split("\n\n---\n")[0]
            continue
        if msg.get("apod_explain"):
            res = explain_apod(get_apod(), lvl)
        else:
            res = answer(msg["question"], [], lvl)
        if not res.get("ok", True):
            return None
        out[lvl] = strip_appendix(res["content"]).split("\n\n---\n")[0]
    return out


def render_compare(cmp):
    st.markdown("**🎚️ Same question, two readers**")
    cols = st.columns(len(cmp))
    for col, (lvl, body) in zip(cols, cmp.items()):
        with col:
            st.markdown(f'<span class="level-pill">{LEVELS[lvl]["icon"]} {lvl}</span>', unsafe_allow_html=True)
            st.markdown(body)
            st.caption(f"{len(body.split())} words")


def render(msg):
    """Draw one chat message (used for history and for new replies)."""
    msg.setdefault("id", new_msg_id())
    if msg["role"] == "user":
        # Escaped, so typed text can never inject HTML. The role-user class lets the CSS style the bubble.
        safe = html.escape(msg["content"]).replace("\n", "<br>")
        st.markdown(f'<div class="role-user">{safe}</div>', unsafe_allow_html=True)
        return
    spec = LEVELS.get(msg.get("level"))
    if spec:
        st.markdown(
            f'<span class="level-pill role-ai">{spec["icon"]} {msg["level"]}</span>',
            unsafe_allow_html=True,
        )
    st.markdown(msg["content"])
    if msg.get("image"):
        st.image(msg["image"]["url"], caption=msg["image"]["title"], width=320)
    if msg.get("ok", True):
        if "quiz" in msg:
            render_quiz(msg["quiz"], msg["id"])
        elif st.button("🧠 Quiz me on this", key=f"quizbtn_{msg['id']}"):
            with st.spinner("Writing a quick quiz..."):
                quiz = generate_quiz(msg["content"], msg.get("level"))
            if quiz is not None:
                msg["quiz"] = quiz
                render_quiz(quiz, msg["id"])
            else:
                st.caption("Couldn't put together a quiz for this one — feel free to try again.")
        can_compare = msg.get("question") or msg.get("apod_explain")
        if can_compare:
            if "compare" in msg:
                render_compare(msg["compare"])
            elif st.button("🎚️ Compare Beginner vs Expert", key=f"cmpbtn_{msg['id']}"):
                with st.spinner("Writing the same answer for two very different readers..."):
                    cmp = compare_levels(msg)
                if cmp:
                    msg["compare"] = cmp
                    render_compare(cmp)
                else:
                    st.caption(
                        "Couldn't build the comparison right now (the free AI quota may be busy) — try again in a minute."
                    )


# ---------- Quiz ----------
def new_msg_id():
    return uuid.uuid4().hex[:8]


QUIZ_PROMPT = (
    "Write exactly 3 multiple-choice questions that test understanding of the text given. "
    "Respond with ONLY valid JSON, no markdown fences and no commentary, in exactly this shape: "
    '{"questions": [{"question": "...", "options": ["...", "...", "...", "..."], '
    '"correct_index": 0, "explanation": "..."}, ...]} '
    "Each question needs exactly 4 short options with exactly one correct answer. Base every "
    "question only on the text given; do not introduce facts that are not in it."
)


def validate_quiz(raw):
    """Validate/sanitize a quiz: 1 to 5 clean multiple-choice questions, or None if unusable."""
    if not isinstance(raw, list) or not raw:
        return None
    cleaned = []
    for q in raw[:5]:
        if not isinstance(q, dict):
            continue
        question, options, idx = q.get("question"), q.get("options"), q.get("correct_index")
        explanation = q.get("explanation", "")
        if (
            not isinstance(question, str) or not question.strip()
            or not isinstance(options, list) or not (2 <= len(options) <= 6)
            or not all(isinstance(o, str) and o.strip() for o in options)
            or not isinstance(idx, int) or not (0 <= idx < len(options))
        ):
            continue
        cleaned.append({
            "question": question.strip()[:500],
            "options": [o.strip()[:200] for o in options],
            "correct_index": idx,
            "explanation": explanation.strip()[:1000] if isinstance(explanation, str) else "",
        })
    return cleaned or None


def generate_quiz(answer_text, level):
    """Ask the model for 3 MCQs on an already-given answer. Returns a clean quiz, or None."""
    if not API_KEY or not MODEL:
        return None
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": QUIZ_PROMPT},
                {"role": "user", "content": f"Text to quiz on:\n{strip_appendix(answer_text)[:3000]}"},
            ],
            max_tokens=900,
            temperature=0.5,
        )
        raw = (resp.choices[0].message.content or "").strip()
    except Exception:
        return None
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    try:
        parsed = json.loads(raw)
    except Exception:
        return None
    questions = parsed.get("questions") if isinstance(parsed, dict) else parsed
    return validate_quiz(questions)


def render_quiz(quiz, msg_id):
    st.markdown("**🧠 Quick check**")
    selections = [
        st.radio(f"{i + 1}. {q['question']}", q["options"], index=None, key=f"quizradio_{msg_id}_{i}")
        for i, q in enumerate(quiz)
    ]
    if st.button("Check answers", key=f"quizcheck_{msg_id}"):
        score = 0
        for i, q in enumerate(quiz):
            correct_text = q["options"][q["correct_index"]]
            if selections[i] == correct_text:
                st.success(f"{i + 1}. Correct! {q['explanation']}")
                score += 1
            elif selections[i] is None:
                st.warning(f"{i + 1}. Not answered. The answer is **{correct_text}**. {q['explanation']}")
            else:
                st.error(f"{i + 1}. Not quite. The answer is **{correct_text}**. {q['explanation']}")
        st.caption(f"Score: {score}/{len(quiz)}")


# ---------- Mission Control story mode ----------
MISSION_PHASES = ["Launch", "Cruise to Mars", "Mars Arrival (EDL)", "Surface Operations", "Return Home"]
MISSION_STATS = {"fuel": "⛽ Fuel", "oxygen": "🫁 Oxygen", "hull": "🛡️ Hull", "morale": "🙂 Crew morale"}
MISSION_MAX_TURNS = 12
MISSION_BEGIN_ACTION = "BEGIN MISSION: describe the crew strapped in on the launch pad and offer the first decision."

MISSION_PROMPT = (
    "You are FLIGHT, the NASA Flight Director in an interactive Mars mission story game. The player is the "
    "mission commander. Each turn: narrate what happens as a result of the player's last action (2-5 sentences, "
    "vivid but scientifically realistic), update the ship status, then offer exactly 3 distinct, meaningful choices. "
    "Ground events in real spaceflight science (launch windows, Hohmann transfer ~7 months, radiation, dust storms, "
    "entry-descent-landing, life support, communication delay of 4-24 minutes). Include ONE short real science fact "
    "related to the situation in 'science_note'. "
    "If the player attempts something physically impossible, unsafe, or nonsensical, do NOT let it succeed: explain in "
    "character why it can't work and let the consequences be realistic. If the player goes off-topic, stay in character "
    "and steer back to the mission. Never invent real missions or claim fictional events happened in real life. "
    "Status changes are small integers between -30 and +15 per stat per turn. Advance 'phase' only when the current "
    "phase's challenge is resolved (usually 2 turns per phase), and only to the next phase in this order: "
    + ", ".join(MISSION_PHASES)
    + ". "
    "Respond with ONLY valid JSON, no markdown fences, exactly in this shape: "
    '{"narration": "...", "status_change": {"fuel": 0, "oxygen": 0, "hull": 0, "morale": 0}, '
    '"phase": "<one of the phases>", "choices": ["...", "...", "..."], "science_note": "...", '
    '"game_over": false, "outcome": null} '
    'Set "game_over": true and "outcome": "success" only when the crew has safely completed Return Home, or '
    '"outcome": "failure" if the mission is lost.'
)


def new_mission():
    return {
        "active": False,
        "turn": 0,
        "phase": MISSION_PHASES[0],
        "status": {"fuel": 100, "oxygen": 100, "hull": 100, "morale": 80},
        "log": [],
        "choices": [],
        "game_over": False,
        "outcome": None,
        "error": None,
    }


def validate_mission_turn(raw, current_phase):
    """Validate and clamp a Mission Control LLM turn dict, or return None if unusable."""
    if not isinstance(raw, dict):
        return None
    narration = raw.get("narration")
    if not isinstance(narration, str) or not narration.strip():
        return None
    narration = narration.strip()[:1500]

    raw_delta = raw.get("status_change")
    if not isinstance(raw_delta, dict):
        raw_delta = {}
    status_change = {}
    for stat in MISSION_STATS:
        val = raw_delta.get(stat, 0)
        if isinstance(val, bool):
            delta = 0
        else:
            try:
                delta = int(val)
            except (TypeError, ValueError):
                delta = 0
        status_change[stat] = max(-30, min(15, delta))

    cur_idx = MISSION_PHASES.index(current_phase) if current_phase in MISSION_PHASES else 0
    cand_phase = raw.get("phase")
    if isinstance(cand_phase, str) and cand_phase in MISSION_PHASES:
        cand_idx = MISSION_PHASES.index(cand_phase)
        phase = cand_phase if cur_idx <= cand_idx <= cur_idx + 1 else current_phase
    else:
        phase = current_phase

    raw_choices = raw.get("choices")
    if not isinstance(raw_choices, list):
        return None
    choices = [c.strip()[:160] for c in raw_choices if isinstance(c, str) and c.strip()][:3]
    if len(choices) < 2:
        return None

    raw_note = raw.get("science_note")
    science_note = raw_note.strip()[:400] if isinstance(raw_note, str) else ""

    game_over = bool(raw.get("game_over"))
    raw_outcome = raw.get("outcome")
    outcome = raw_outcome if raw_outcome in ("success", "failure") else None

    return {
        "narration": narration,
        "status_change": status_change,
        "phase": phase,
        "choices": choices,
        "science_note": science_note,
        "game_over": game_over,
        "outcome": outcome,
    }


def mission_messages(mission, action, level):
    messages = [{"role": "system", "content": MISSION_PROMPT}]
    for entry in mission["log"][-6:]:
        if entry["role"] == "user":
            messages.append({"role": "user", "content": f"Commander: {entry['content']}"})
        else:
            messages.append({"role": "assistant", "content": entry["content"]})
    s = mission["status"]
    messages.append(
        {
            "role": "user",
            "content": (
                f"CURRENT PHASE: {mission['phase']}\n"
                f"TURN: {mission['turn'] + 1} of {MISSION_MAX_TURNS}\n"
                f"SHIP STATUS: fuel {s['fuel']}, oxygen {s['oxygen']}, hull {s['hull']}, morale {s['morale']}\n"
                f"COMMANDER'S ACTION: {action}\n\n"
                f"READER LEVEL for the narration: {level}. {LEVELS[level]['rules']} "
                "(Apply the reader level only to the wording of narration, choices and science_note; "
                "ignore any length rule and still return the JSON shape exactly.)"
            ),
        }
    )
    return messages


def mission_turn(action, level):
    """Run one Mission Control turn, mutating st.session_state.mission only on valid output."""
    mission = st.session_state.mission
    if not API_KEY or not MODEL:
        mission["error"] = "The tutor isn't configured yet: the LLM_API_KEY and LLM_MODEL secrets are required."
        return

    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
    messages = mission_messages(mission, action, level)

    raw = ""
    for attempt in range(2):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                max_tokens=1200,
                temperature=0.8,
            )
            raw = (resp.choices[0].message.content or "").strip()
            break
        except RateLimitError:
            if attempt == 0:
                time.sleep(5)
                continue
            mission["error"] = "The free AI quota is busy right now. Please wait a minute and try again."
            return
        except Exception as e:
            mission["error"] = f"Lost contact with Mission Control ({type(e).__name__}). Please try again."
            return

    cleaned = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    data = None
    try:
        data = json.loads(cleaned)
    except Exception:
        match = re.search(r"\{.*\}", cleaned, re.S)
        if match:
            try:
                data = json.loads(match.group(0))
            except Exception:
                data = None

    parsed = validate_mission_turn(data, mission["phase"])
    if parsed is None:
        mission["error"] = "Static on the line — the Flight Director's reply was garbled. Try again."
        return

    if action != MISSION_BEGIN_ACTION:
        mission["log"].append(
            {
                "role": "user",
                "content": action,
                "science_note": None,
                "phase": mission["phase"],
                "delta": None,
            }
        )

    for stat, delta in parsed["status_change"].items():
        mission["status"][stat] = max(0, min(100, mission["status"][stat] + delta))

    mission["phase"] = parsed["phase"]
    mission["choices"] = parsed["choices"]
    mission["turn"] += 1
    mission["log"].append(
        {
            "role": "assistant",
            "content": parsed["narration"],
            "science_note": parsed["science_note"] or None,
            "phase": parsed["phase"],
            "delta": parsed["status_change"],
        }
    )

    if any(v <= 0 for v in mission["status"].values()):
        game_over = True
        outcome = "failure"
    elif mission["turn"] >= MISSION_MAX_TURNS:
        game_over = True
        outcome = "success"
    else:
        game_over = parsed["game_over"]
        outcome = parsed["outcome"]
        if game_over and outcome is None:
            outcome = "failure" if any(v < 20 for v in mission["status"].values()) else "success"
        elif not game_over:
            outcome = None

    mission["game_over"] = game_over
    mission["outcome"] = outcome
    mission["active"] = True
    mission["error"] = None

    if game_over and outcome == "success":
        st.session_state.setdefault("mission_log", {t: 0 for t in MISSION_TOPICS})
        st.session_state.mission_log["Exploration & Tech"] = (
            st.session_state.mission_log.get("Exploration & Tech", 0) + 1
        )


def render_mission(level):
    """Render the Mission Control interactive Mars mission view."""
    mission = st.session_state.mission
    st.markdown(
        '<div class="hero-title">🛰️ <span class="grad">Mission Control</span></div>'
        '<p class="hero-sub">Command a crewed mission to Mars. Every choice has consequences.</p>',
        unsafe_allow_html=True,
    )

    if not mission["active"] and not mission["log"]:
        st.markdown(
            "Take the helm as Mission Commander for a 5-phase crewed Mars expedition: "
            "**Launch**, **Cruise to Mars**, **Mars Arrival (EDL)**, **Surface Operations**, and **Return Home**. "
            "Watch your fuel, oxygen, hull, and crew morale—if any drops to 0%, the mission is lost."
        )
        if mission["error"]:
            st.error(mission["error"])
        if st.button("🚀 Begin mission", type="primary", key="mission_begin"):
            with st.spinner("📡 Establishing link with Flight..."):
                mission_turn(MISSION_BEGIN_ACTION, level)
            st.rerun()
        return

    idx = MISSION_PHASES.index(mission["phase"]) if mission["phase"] in MISSION_PHASES else 0
    st.progress(
        (idx + 1) / len(MISSION_PHASES),
        text=f"Phase {idx + 1}/{len(MISSION_PHASES)} — {mission['phase']} · Turn {mission['turn']}/{MISSION_MAX_TURNS}",
    )

    last_delta = next(
        (e["delta"] for e in reversed(mission["log"]) if e["role"] == "assistant" and e.get("delta")),
        {},
    )
    cols = st.columns(4)
    for col, (stat_key, stat_label) in zip(cols, MISSION_STATS.items()):
        d = last_delta.get(stat_key, 0)
        col.metric(stat_label, f"{mission['status'][stat_key]}%", delta=d if d else None)

    for entry in mission["log"]:
        if entry["role"] == "user":
            with st.chat_message("user", avatar=AVATARS["user"]):
                safe = html.escape(entry["content"]).replace("\n", "<br>")
                st.markdown(f'<div class="role-user">{safe}</div>', unsafe_allow_html=True)
        else:
            with st.chat_message("assistant", avatar="🎧"):
                st.markdown(
                    f'<span class="level-pill role-ai">{html.escape(entry["phase"])}</span>',
                    unsafe_allow_html=True,
                )
                st.markdown(entry["content"])
                if entry.get("science_note"):
                    st.caption(f"🔬 {entry['science_note']}")

    if mission["error"]:
        st.error(mission["error"])

    if mission["game_over"]:
        summary = " · ".join(f"{lbl}: {mission['status'][k]}%" for k, lbl in MISSION_STATS.items())
        if mission["outcome"] == "success":
            st.success(f"🏆 Mission accomplished! The crew made it home safely. ({summary})")
        else:
            st.error(f"💥 Mission lost. Flight Control has terminated the mission. ({summary})")
        if st.button("🔁 New mission", key="mission_restart"):
            st.session_state.mission = new_mission()
            st.rerun()
        return

    chosen = None
    for i, choice in enumerate(mission["choices"]):
        if st.button(f"{i + 1}. {choice}", key=f"mchoice_{mission['turn']}_{i}", use_container_width=True):
            chosen = choice

    typed = st.chat_input("Radio your command to the Flight Director... 🛰️", key="mission_input")
    action = chosen or (typed.strip()[:300] if typed and typed.strip() else None)
    if action:
        with st.spinner("📡 Transmitting..."):
            mission_turn(action, level)
        st.rerun()


# ---------- Saved chats ----------
# Chats are kept in the visitor's own browser session and are never sent to a server for storage.
# To keep one for good, the visitor downloads it and can load it back later.
MAX_CHATS = 12
MAX_UPLOAD_BYTES = 2_000_000


def short_title(text, limit=34):
    """A short, safe sidebar title (markdown characters removed)."""
    text = re.sub(r"[\\`*_\[\]()<>#~|]", "", " ".join(str(text).split()))
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def new_chat():
    return {"id": uuid.uuid4().hex[:8], "title": "New chat", "messages": []}


def current_chat():
    return st.session_state.chats[st.session_state.current]


def trim_chats():
    """Keep the list short by dropping the oldest chats (never the open one)."""
    chats = st.session_state.chats
    for cid in list(chats):
        if len(chats) <= MAX_CHATS:
            break
        if cid != st.session_state.current:
            del chats[cid]


def start_new_chat():
    if current_chat()["messages"]:  # don't pile up empty chats
        chat = new_chat()
        st.session_state.chats[chat["id"]] = chat
        st.session_state.current = chat["id"]
        trim_chats()


def open_chat(chat_id):
    st.session_state.current = chat_id


def delete_current_chat():
    chats = st.session_state.chats
    chats.pop(st.session_state.current, None)
    if not chats:
        chat = new_chat()
        chats[chat["id"]] = chat
    st.session_state.current = list(chats)[-1]


def chat_to_json(chat):
    payload = {
        "app": "ask-the-cosmos",
        "version": 1,
        "title": chat["title"],
        "messages": [
            {k: m[k] for k in ("role", "content", "level", "quiz") if k in m} for m in chat["messages"]
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def chat_to_markdown(chat):
    lines = [f"# {chat['title']}", ""]
    for m in chat["messages"]:
        if m["role"] == "user":
            lines += [f"**You:** {m['content']}", ""]
        else:
            lines += [f"**Cosmos ({m.get('level', 'answer')}):**", "", m["content"], ""]
    return "\n".join(lines)


def parse_chat_file(raw):
    """Validate an uploaded chat file and return a clean chat. Raises ValueError with a friendly message."""
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("That file is too big to be a saved chat.")
    try:
        data = json.loads(raw.decode("utf-8"))
    except Exception:
        raise ValueError("That doesn't look like a saved Cosmos chat file.")
    if not isinstance(data, dict) or not isinstance(data.get("messages"), list):
        raise ValueError("That doesn't look like a saved Cosmos chat file.")

    messages = []
    for m in data["messages"][:200]:
        if not isinstance(m, dict):
            continue
        role, content = m.get("role"), m.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str) or not content.strip():
            continue
        msg = {"role": role, "content": content[:20000], "id": new_msg_id()}
        level = m.get("level")
        if role == "assistant" and isinstance(level, str) and level in LEVELS:
            msg["level"] = level
        if role == "assistant":
            quiz = validate_quiz(m.get("quiz"))
            if quiz is not None:
                msg["quiz"] = quiz
        messages.append(msg)
    if not messages:
        raise ValueError("That chat file has no messages in it.")

    title = data.get("title") if isinstance(data.get("title"), str) else ""
    first_question = next((m["content"] for m in messages if m["role"] == "user"), "Saved chat")
    chat = new_chat()
    chat["title"] = short_title(title or first_question) or "Saved chat"
    chat["messages"] = messages
    return chat


def load_uploaded_chat():
    """Runs when a file is chosen in the uploader."""
    n = st.session_state.upload_n
    st.session_state.upload_error = None
    f = st.session_state.get(f"chat_upload_{n}")
    st.session_state.upload_n = n + 1  # a fresh, empty uploader appears afterwards
    if f is None:
        return
    try:
        if f.size > MAX_UPLOAD_BYTES:
            raise ValueError("That file is too big to be a saved chat.")
        chat = parse_chat_file(f.getvalue())
    except ValueError as e:
        st.session_state.upload_error = str(e)
        return
    st.session_state.chats[chat["id"]] = chat
    st.session_state.current = chat["id"]
    trim_chats()
    for m in chat["messages"]:
        if m["role"] == "user":
            log_topics(m["content"])


# ---------- Interface ----------
inject_css()

if "suggestions" not in st.session_state:
    # New session (including every page refresh) = new random questions
    st.session_state.suggestions = random.sample(QUESTION_POOL, SUGGESTION_COUNT)

if "mission_log" not in st.session_state:
    st.session_state.mission_log = {t: 0 for t in MISSION_TOPICS}

if "chats" not in st.session_state:
    first = new_chat()
    st.session_state.chats = {first["id"]: first}
    st.session_state.current = first["id"]
    st.session_state.upload_n = 0
    st.session_state.upload_error = None

if "mission" not in st.session_state:
    st.session_state.mission = new_mission()

with st.sidebar:
    st.markdown("### 🧭 Mode")
    mode = st.radio(
        "Mode",
        ["💬 Tutor", "🛰️ Mission Control"],
        key="app_mode",
        horizontal=True,
        label_visibility="collapsed",
    )

    st.markdown("### 🎚️ Reading level")
    level = st.selectbox("Explain it like I'm a...", list(LEVELS), index=1)
    st.caption(f"{LEVELS[level]['icon']} {LEVELS[level]['blurb']}")

    clicked = None
    if mode == "💬 Tutor":
        st.markdown("### 💬 Your chats")
        st.button("➕ New chat", key="new_chat", on_click=start_new_chat)
        for cid in reversed(list(st.session_state.chats)):  # newest first
            saved = st.session_state.chats[cid]
            marker = "●" if cid == st.session_state.current else "○"
            st.button(f"{marker} {saved['title']}", key=f"open_{cid}", on_click=open_chat, args=(cid,))
        with st.expander("💾 Save or load a chat"):
            st.caption(
                "Chats live only in this browser session and are not stored on any server. "
                "Download one to keep it, then load it back whenever you like."
            )
            open_one = current_chat()
            st.download_button(
                "Download chat (.json)", data=chat_to_json(open_one), file_name="cosmos-chat.json",
                mime="application/json", disabled=not open_one["messages"],
            )
            st.download_button(
                "Readable copy (.md)", data=chat_to_markdown(open_one), file_name="cosmos-chat.md",
                mime="text/markdown", disabled=not open_one["messages"],
            )
            st.file_uploader(
                "Load a saved chat", type=["json"], key=f"chat_upload_{st.session_state.upload_n}",
                on_change=load_uploaded_chat,
            )
            if st.session_state.get("upload_error"):
                st.error(st.session_state.upload_error)
            st.button("🗑️ Delete this chat", on_click=delete_current_chat, disabled=not open_one["messages"])

        st.markdown("### 🎲 Try a question")
        if st.button("🔀 Shuffle questions", type="primary"):
            st.session_state.suggestions = new_suggestions(exclude=st.session_state.suggestions)
        for ex in st.session_state.suggestions:
            if st.button(ex):
                clicked = ex

        with st.expander("🗺️ Mission log"):
            st.caption("Topics you've explored this visit.")
            for topic in MISSION_TOPICS:
                count = st.session_state.mission_log.get(topic, 0)
                icon, label = tier_for(count)
                st.progress(min(count / 6, 1.0), text=f"{icon} {topic} — {label}")
    else:
        st.markdown("### 🛰️ Mission")
        st.caption(
            "Keep **Fuel**, **Oxygen**, **Hull**, and **Crew morale** above 0% across all 5 mission phases "
            f"(up to {MISSION_MAX_TURNS} turns)."
        )
        if st.button("🛑 Abort & restart", key="mission_abort"):
            st.session_state.mission = new_mission()
            st.rerun()

if mode == "🛰️ Mission Control":
    render_mission(level)
    st.stop()

st.markdown(
    '<div class="hero-title">🚀 <span class="grad">Ask the Cosmos</span></div>'
    '<p class="hero-sub">Ask anything about space, and choose how deep the explanation goes. '
    '<span style="opacity:.45;font-size:.75rem">v2.2</span></p>',
    unsafe_allow_html=True,
)

explain_apod_clicked = False
apod, apod_error = load_apod()
with st.expander("Today's NASA picture", expanded=apod is None):
    if apod:
        st.subheader(apod.get("title", ""))
        media_url = apod.get("url", "")
        if apod.get("media_type") == "image" and media_url:
            st.image(media_url)
        elif apod.get("media_type") == "video" and media_url:
            if media_url.lower().endswith((".mp4", ".webm", ".mov")) or "youtube.com" in media_url or "youtu.be" in media_url:
                st.video(media_url)
            else:
                st.markdown(f"🎬 [Watch today's NASA video]({media_url})")
        elif media_url:
            st.markdown(f"🔗 [Open today's NASA feature]({media_url})")
        st.write(apod.get("explanation", "")[:400] + "...")
        if apod.get("explanation"):
            explain_apod_clicked = st.button(
                f"✨ Explain this picture at my level ({level})",
                key="apod_explain",
                type="primary",
            )
    else:
        st.caption(
            "Couldn't load Today's NASA Picture right now. "
            f"Details: {apod_error or 'unknown error'}. Click retry in a moment."
        )
        if st.button("🔄 Retry loading picture", key="apod_retry"):
            st.rerun()

chat = current_chat()

for m in chat["messages"]:
    with st.chat_message(m["role"], avatar=AVATARS[m["role"]]):
        render(m)

prompt = st.chat_input("Launch a question into the cosmos... 🚀") or clicked
is_apod = False
if not prompt and explain_apod_clicked and apod:
    prompt = f"✨ Explain today's NASA picture: {apod.get('title', 'Astronomy Picture of the Day')}"
    is_apod = True

if prompt:
    history = list(chat["messages"])
    first_message = not chat["messages"]
    if first_message:
        chat["title"] = short_title(prompt) or "New chat"
    log_topics(prompt)
    user_msg = {"role": "user", "content": prompt, "id": new_msg_id()}
    chat["messages"].append(user_msg)
    with st.chat_message("user", avatar=AVATARS["user"]):
        render(user_msg)
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        with st.spinner("📡 Contacting mission control..."):
            result = explain_apod(apod, level) if is_apod else answer(prompt, history, level)
        reply = {"role": "assistant", "level": level, "id": new_msg_id(), **result}
        if is_apod:
            reply["apod_explain"] = True
        else:
            reply["question"] = prompt
        render(reply)
    chat["messages"].append(reply)
    st.rerun()  # refresh the sidebar so the title, mission log, and chat list all stay in sync
