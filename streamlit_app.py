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
try:
    from zoneinfo import ZoneInfo
except ImportError:
    ZoneInfo = None

import requests
import streamlit as st
import streamlit.components.v1 as components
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
FEATURED_LAUNCHES = [
    ("🕳️ Deep Space Physics", "What would happen if you fell into a black hole?"),
    ("☄️ Live NASA Asteroid Radar", "Are any near-Earth asteroids passing close by this week?"),
    ("🪐 Live Exoplanet Count", "How many exoplanets have been discovered so far?"),
    ("🧪 Guardrail Test (False Premise)", "Tell me about the Apollo 25 moon landing"),
]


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

HOLO_ORB_HTML = (
    '<div class="holo-wrap" aria-hidden="true">'
    '<div class="holo-scene">'
    '<div class="holo-core"></div>'
    '<div class="holo-ring r1"></div>'
    '<div class="holo-ring r2"></div>'
    '<div class="holo-ring r3"></div>'
    "</div>"
    "</div>"
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;700&display=swap');

/* Starry background + overhead aurora crown */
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
    radial-gradient(ellipse 85% 38% at 50% -8%, rgba(124,92,255,.36), rgba(77,225,255,.14) 48%, rgba(0,0,0,0) 75%),
    radial-gradient(ellipse 70% 55% at 12% 0%, rgba(98,56,190,.42), rgba(0,0,0,0) 70%),
    radial-gradient(ellipse 60% 50% at 100% 100%, rgba(18,90,160,.40), rgba(0,0,0,0) 70%);
  background-size:
    331px 283px, 331px 283px, 331px 283px,
    197px 229px, 197px 229px, 197px 229px,
    523px 461px, 523px 461px,
    439px 373px, 439px 373px,
    281px 317px, 281px 317px,
    100% 100%, 100% 100%, 100% 100%;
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
  translate: calc(var(--mx, 0) * -24px) calc(var(--my, 0) * -18px);
  transition: translate .22s ease-out;
}
.stApp::after {
  content: ""; position: fixed; right: 90px; top: 120px; width: 170px; height: 170px;
  background: url("__BLUE__") no-repeat center / contain;
  opacity: .85; z-index: -1; pointer-events: none;
  animation: floaty 18s ease-in-out infinite alternate-reverse;
  translate: calc(var(--mx, 0) * 15px) calc(var(--my, 0) * 11px);
  transition: translate .22s ease-out;
}
@keyframes floaty {
  from { transform: translateY(0) rotate(0deg); }
  to   { transform: translateY(-18px) rotate(3deg); }
}
@keyframes pulseDot {
  0%, 100% { opacity: 1; transform: scale(1); }
  50%      { opacity: .45; transform: scale(.8); }
}
@keyframes critPulse {
  0%, 100% { box-shadow: 0 0 8px rgba(255,77,109,.45); }
  50%      { box-shadow: 0 0 18px rgba(255,77,109,.85); }
}
@media (max-width: 700px) {
  .stApp::before { opacity: .3; width: 240px; height: 240px; }
  .stApp::after  { opacity: .4; width: 120px; height: 120px; }
}
@media (prefers-reduced-motion: reduce) {
  .stApp::before, .stApp::after, .tele-dot, .fill-crit,
  .cosmos-sky::before, .shooting-star, .holo-ring { animation: none !important; translate: none !important; }
  .shooting-star { display: none !important; }
}

/* Custom dark-space scrollbar */
* { scrollbar-width: thin; scrollbar-color: rgba(124,92,255,.55) #060818; }
::-webkit-scrollbar { width: 9px; height: 9px; }
::-webkit-scrollbar-track { background: #060818; }
::-webkit-scrollbar-thumb {
  background: linear-gradient(180deg, rgba(124,92,255,.68), rgba(77,225,255,.52));
  border-radius: 999px; border: 2px solid #060818;
}
::-webkit-scrollbar-thumb:hover {
  background: linear-gradient(180deg, #9b7bff, #4de1ff);
}

/* Ambient twinkling stars, 3D perspective horizon grid & shooting stars */
.cosmos-sky { position: fixed; inset: 0; z-index: -1; pointer-events: none; overflow: hidden; }
.cosmos-sky::before {
  content: ""; position: absolute; inset: 0;
  background-image:
    radial-gradient(2px 2px at 14% 18%, #ffffff, rgba(0,0,0,0)),
    radial-gradient(2px 2px at 28% 62%, #bfe6ff, rgba(0,0,0,0)),
    radial-gradient(2.2px 2.2px at 76% 22%, #ffe6b8, rgba(0,0,0,0)),
    radial-gradient(1.8px 1.8px at 84% 54%, #ffffff, rgba(0,0,0,0)),
    radial-gradient(2px 2px at 42% 12%, #d8e2ff, rgba(0,0,0,0)),
    radial-gradient(1.8px 1.8px at 19% 82%, #ffe6b8, rgba(0,0,0,0)),
    radial-gradient(2px 2px at 63% 78%, #bfe6ff, rgba(0,0,0,0));
  animation: starTwinkle 4.8s ease-in-out infinite alternate;
  translate: calc(var(--mx, 0) * 5px) calc(var(--my, 0) * 4px);
  transition: translate .3s ease-out;
}
.cosmos-sky::after {
  content: ""; position: absolute; left: -20%; right: -20%; bottom: -8%; height: 42vh;
  background-image:
    linear-gradient(rgba(77,225,255,.16) 1px, transparent 1px),
    linear-gradient(90deg, rgba(124,92,255,.16) 1px, transparent 1px);
  background-size: 46px 46px;
  transform: perspective(420px) rotateX(68deg);
  transform-origin: center bottom;
  -webkit-mask-image: radial-gradient(ellipse 65% 75% at 50% 100%, rgba(0,0,0,.65), transparent 76%);
  mask-image: radial-gradient(ellipse 65% 75% at 50% 100%, rgba(0,0,0,.65), transparent 76%);
}
@keyframes starTwinkle {
  0%   { opacity: .22; }
  50%  { opacity: .85; }
  100% { opacity: .38; }
}
.shooting-star {
  position: absolute; top: 11%; left: 68%; width: 130px; height: 2px; opacity: 0;
  background: linear-gradient(90deg, rgba(255,255,255,.95), rgba(77,225,255,.45), rgba(0,0,0,0));
  border-radius: 999px; filter: drop-shadow(0 0 6px rgba(140,230,255,.85));
  transform: rotate(-28deg);
  animation: cometStreak 11s ease-out infinite;
}
.shooting-star.s2 {
  top: 26%; left: 36%; width: 105px;
  animation-duration: 15s; animation-delay: 6.5s;
}
@keyframes cometStreak {
  0%   { opacity: 0; transform: rotate(-28deg) translateX(0); }
  2%   { opacity: .95; }
  9%   { opacity: 0; transform: rotate(-28deg) translateX(-340px); }
  100% { opacity: 0; transform: rotate(-28deg) translateX(-340px); }
}

/* Readable light text + cohesive font hierarchy */
.stApp, .stApp .stMarkdown, .stApp .stMarkdown p, .stApp .stMarkdown li,
.stApp label, .stApp [data-testid="stCaptionContainer"] { color: #e8ecff; }
.stApp a { color: #8ab4ff; }
.stMarkdown p, .stMarkdown li { font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif; line-height: 1.6; }
h1, h2, h3, h4, button p, .hero-title { font-family: 'Space Grotesk', 'Segoe UI', sans-serif; }
.hud-mono, .telemetry-bar, .level-pill, .gauge-val, .cmp-meta { font-family: 'JetBrains Mono', monospace; }

.block-container { padding-top: 2rem; max-width: 880px; }

/* Observatory & Flight Deck Hero Banner */
.hero-card {
  position: relative; padding: 18px 22px 16px 22px; margin-bottom: 1rem;
  border-radius: 20px; border: 1px solid rgba(124,92,255,.32);
  background: radial-gradient(ellipse 80% 120% at 15% 0%, rgba(124,92,255,.18), rgba(0,0,0,0) 60%),
    linear-gradient(135deg, rgba(14,19,56,.78), rgba(7,10,32,.84));
  box-shadow: 0 10px 32px rgba(4,6,22,.55), inset 0 1px 0 rgba(255,255,255,.08);
}
.hero-card::after {
  content: ""; position: absolute; left: 20px; right: 20px; bottom: 0; height: 1px;
  background: linear-gradient(90deg, transparent, rgba(77,225,255,.55), rgba(255,154,213,.45), transparent);
}
.telemetry-bar { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }
.tele-pill {
  display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px; border-radius: 999px;
  font-size: .72rem; letter-spacing: .04em; color: #c7d4ff;
  background: rgba(16,23,68,.85); border: 1px solid rgba(130,150,255,.28);
}
.tele-dot {
  width: 7px; height: 7px; border-radius: 50%; background: #38ef7d;
  box-shadow: 0 0 8px #38ef7d; animation: pulseDot 2.2s ease-in-out infinite;
}
.hero-title { font-size: 2.65rem; font-weight: 700; margin: 0; line-height: 1.12; }
.hero-title .grad { background: linear-gradient(90deg, #ffd9a0, #ff9ad5 45%, #8ab4ff);
  -webkit-background-clip: text; background-clip: text; color: transparent;
  -webkit-text-fill-color: transparent; }
.hero-sub { color: #b5bff0 !important; margin: .35rem 0 0 0; font-size: 1.02rem; }
.hero-layout { display: flex; align-items: center; justify-content: space-between; gap: 18px; }
.hero-copy { flex: 1; min-width: 0; }
.holo-wrap { flex: 0 0 auto; width: 82px; height: 82px; perspective: 520px; display: flex; align-items: center; justify-content: center; }
.holo-scene { position: relative; width: 72px; height: 72px; transform-style: preserve-3d; transform: rotateX(16deg) rotateZ(-10deg); }
.holo-core {
  position: absolute; inset: 21px; border-radius: 50%;
  background: radial-gradient(circle at 32% 30%, #ffffff, #7ff0ff 32%, #7c5cff 68%, #1b1452);
  box-shadow: 0 0 18px rgba(77,225,255,.85), 0 0 34px rgba(124,92,255,.55);
}
.holo-ring {
  position: absolute; inset: 2px; border-radius: 50%;
  border: 1.5px solid rgba(77,225,255,.65);
  box-shadow: 0 0 10px rgba(77,225,255,.25);
  transform-style: preserve-3d;
}
.holo-ring::after {
  content: ""; position: absolute; top: -3px; left: 50%; width: 6px; height: 6px;
  margin-left: -3px; border-radius: 50%; background: #ffe6a8;
  box-shadow: 0 0 8px #ffe6a8, 0 0 14px #ff5fc8;
}
.holo-ring.r1 { animation: orbit1 7.5s linear infinite; border-color: rgba(77,225,255,.72); }
.holo-ring.r2 { animation: orbit2 10s linear infinite; border-color: rgba(255,154,213,.68); }
.holo-ring.r3 { animation: orbit3 12.5s linear infinite; border-color: rgba(168,144,255,.65); }
@keyframes orbit1 {
  from { transform: rotateX(68deg) rotateY(12deg) rotateZ(0deg); }
  to   { transform: rotateX(68deg) rotateY(12deg) rotateZ(360deg); }
}
@keyframes orbit2 {
  from { transform: rotateX(58deg) rotateY(-52deg) rotateZ(0deg); }
  to   { transform: rotateX(58deg) rotateY(-52deg) rotateZ(360deg); }
}
@keyframes orbit3 {
  from { transform: rotateX(-62deg) rotateY(46deg) rotateZ(0deg); }
  to   { transform: rotateX(-62deg) rotateY(46deg) rotateZ(360deg); }
}
@media (max-width: 560px) { .holo-wrap { width: 60px; height: 60px; } .holo-scene { transform: scale(.78) rotateX(16deg); } }

/* Interactive 3D tilt cards + moving specular hologram glare */
.hero-card, .onboard-step, .gauge-card, .dossier-card, .daily-card {
  position: relative; overflow: hidden;
  transform: perspective(900px) rotateX(var(--rx, 0deg)) rotateY(var(--ry, 0deg)) translate3d(0, var(--lift, 0px), 0);
  transition: transform .18s cubic-bezier(.2,.8,.2,1), box-shadow .22s ease, border-color .22s ease;
  box-shadow: 0 12px 28px rgba(3,5,20,.65), 0 3px 0 rgba(124,92,255,.22), inset 0 1px 0 rgba(255,255,255,.12);
}
.onboard-step:hover, .gauge-card:hover, .dossier-card:hover, .daily-card:hover {
  --lift: -3px; border-color: rgba(77,225,255,.52);
  box-shadow: 0 16px 34px rgba(4,8,30,.78), 0 4px 0 rgba(77,225,255,.28), inset 0 1px 0 rgba(255,255,255,.18);
}
.hero-card::before, .onboard-step::before, .gauge-card::before, .dossier-card::before, .daily-card::before {
  content: ""; position: absolute; inset: 0; pointer-events: none; border-radius: inherit;
  opacity: var(--glare-op, 0); transition: opacity .25s ease;
  background: radial-gradient(260px circle at var(--gx, 50%) var(--gy, 50%), rgba(255,255,255,.15), rgba(77,225,255,.06) 42%, transparent 72%);
}

/* Onboarding 3-card grid & Quick-launch deck */
.onboard-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: .75rem 0 1rem 0; }
.onboard-step {
  padding: 14px 16px; border-radius: 16px;
  background: linear-gradient(145deg, rgba(16,22,64,.78), rgba(8,12,38,.86));
  border: 1px solid rgba(124,92,255,.28);
  box-shadow: inset 0 1px 0 rgba(255,255,255,.06);
}
.onboard-title { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: .95rem;
  color: #f0f4ff; margin-bottom: 4px; }
.onboard-desc { font-size: .84rem; color: #aeb8e6; line-height: 1.45; }
@media (max-width: 640px) { .onboard-grid { grid-template-columns: 1fr; } }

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
  box-shadow: 0 12px 28px rgba(3,5,20,.68), 0 3px 0 rgba(77,225,255,.2), 0 0 22px rgba(77,225,255,.14), inset 0 1px 0 rgba(255,255,255,.14), inset 0 0 36px rgba(124,92,255,.14);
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

/* Side-by-side level comparison cards inside chat (scoped via :has(.cmp-head) so button rows stay clean) */
[data-testid="stChatMessage"] [data-testid="stColumn"]:has(.cmp-head),
[data-testid="stChatMessage"] [data-testid="column"]:has(.cmp-head) {
  background: rgba(8,12,38,.68); border: 1px solid rgba(140,160,255,.28);
  border-radius: 14px; padding: 14px 16px;
}
.cmp-head {
  display: flex; justify-content: space-between; align-items: center; gap: 8px;
  padding-bottom: 8px; margin-bottom: 10px; border-bottom: 1px solid rgba(150,165,255,.2);
}
.cmp-beginner { border-bottom-color: rgba(56,239,125,.45); }
.cmp-expert   { border-bottom-color: rgba(255,154,213,.45); }
.cmp-title { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: .88rem; color: #f2f5ff; }
.cmp-meta  { font-size: .72rem; color: #9db2ff; background: rgba(24,32,80,.85);
  padding: 2px 8px; border-radius: 999px; border: 1px solid rgba(130,150,255,.25); }

/* Mission Control: Trajectory Stepper, Gauges, Dossier & Science Callout */
.phase-track {
  display: flex; flex-wrap: wrap; align-items: center; gap: 6px;
  padding: 10px 12px; margin-bottom: 10px; border-radius: 14px;
  background: rgba(10,14,42,.82); border: 1px solid rgba(124,92,255,.3);
}
.phase-node {
  flex: 1 1 110px; text-align: center; padding: 6px 8px; border-radius: 10px;
  font-family: 'JetBrains Mono', monospace; font-size: .74rem; letter-spacing: .02em;
  border: 1px solid rgba(130,150,255,.18); color: #8c98cf; background: rgba(16,20,52,.55);
}
.phase-node.is-done {
  color: #7ef7b4; border-color: rgba(56,239,125,.4); background: rgba(18,52,48,.55);
}
.phase-node.is-active {
  color: #ffffff; font-weight: 600; border-color: #4de1ff;
  background: linear-gradient(135deg, rgba(124,92,255,.45), rgba(77,225,255,.32));
  box-shadow: 0 0 14px rgba(77,225,255,.32);
}
.phase-turn {
  font-family: 'JetBrains Mono', monospace; font-size: .74rem; color: #ffd9a0;
  padding: 6px 10px; border-radius: 10px; background: rgba(34,26,64,.8);
  border: 1px solid rgba(255,217,160,.35);
}
.gauge-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 14px; }
@media (max-width: 640px) { .gauge-grid { grid-template-columns: repeat(2, 1fr); } }
.gauge-card {
  padding: 12px 14px; border-radius: 14px;
  background: linear-gradient(145deg, rgba(14,20,58,.86), rgba(8,11,34,.92));
  border: 1px solid rgba(130,150,255,.26);
}
.gauge-top { display: flex; justify-content: space-between; align-items: center; font-size: .82rem; color: #c4ceff; }
.gauge-val { font-size: 1.45rem; font-weight: 600; color: #fff; margin: 4px 0 8px 0; }
.delta-pos { font-family: 'JetBrains Mono', monospace; font-size: .74rem; color: #5ef5a3; }
.delta-neg { font-family: 'JetBrains Mono', monospace; font-size: .74rem; color: #ff7b93; }
.gauge-bar { height: 9px; border-radius: 999px; background: rgba(255,255,255,.09); overflow: hidden; box-shadow: inset 0 2px 4px rgba(0,0,0,.6); }
.gauge-fill { height: 100%; border-radius: 999px; transition: width .35s ease; box-shadow: inset 0 1px 2px rgba(255,255,255,.5), 0 0 10px rgba(77,225,255,.35); }
.fill-good { background: linear-gradient(90deg, #38ef7d, #4de1ff); }
.fill-warn { background: linear-gradient(90deg, #ffb347, #ffd97d); }
.fill-crit { background: linear-gradient(90deg, #ff4d6d, #ff758f); animation: critPulse 1.8s ease-in-out infinite; }
.science-callout {
  margin-top: 10px; padding: 10px 14px; border-radius: 10px; font-size: .88rem; line-height: 1.45;
  color: #d6ebff; border-left: 3px solid #4de1ff; background: rgba(14,32,74,.65);
}
.dossier-card {
  padding: 18px 20px; margin-bottom: 14px; border-radius: 18px;
  background: linear-gradient(145deg, rgba(16,22,64,.84), rgba(9,13,40,.92));
  border: 1px solid rgba(77,225,255,.32); box-shadow: 0 8px 28px rgba(4,6,22,.5);
}
.dossier-title { font-family: 'Space Grotesk', sans-serif; font-size: 1.15rem; font-weight: 700;
  color: #ffffff; margin-bottom: 6px; }
.dossier-text { font-size: .94rem; color: #cfd8ff; line-height: 1.55; margin-bottom: 12px; }
.dossier-tip { padding: 9px 12px; border-radius: 10px; font-size: .86rem; color: #dbe6ff;
  background: rgba(124,92,255,.16); border: 1px solid rgba(124,92,255,.35); }

/* Daily streak badge & daily login question card */
.streak-box {
  padding: 10px 12px; margin: .35rem 0 .55rem 0; border-radius: 14px;
  background: linear-gradient(135deg, rgba(52,28,74,.78), rgba(18,18,52,.88));
  border: 1px solid rgba(255,184,77,.45);
}
.streak-num { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 1.05rem; color: #ffe29a; }
.streak-sub { font-size: .78rem; color: #cbd4ff; margin-top: 2px; }
.daily-card {
  padding: 14px 18px; margin-bottom: 10px; border-radius: 16px;
  border: 1px solid rgba(255,190,92,.48);
  background: radial-gradient(ellipse 70% 120% at 0% 0%, rgba(255,179,71,.18), rgba(0,0,0,0) 60%),
    linear-gradient(135deg, rgba(24,22,68,.92), rgba(11,14,42,.95));
}
.daily-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; }
.daily-title { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 1.08rem; color: #ffe6a8; }
[data-testid="stSidebar"] iframe[height="0"],
[data-testid="stSidebar"] div:has(> iframe[height="0"]) {
  height: 0 !important; min-height: 0 !important; margin: 0 !important; padding: 0 !important; overflow: hidden !important;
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

/* Main-area & Primary buttons (tactile 3D flight-deck key depth) */
[data-testid="stMain"] .stButton button {
  border-radius: 14px; color: #eef2ff !important; padding: .58rem 1.05rem;
  border: 1px solid rgba(130,150,255,.42);
  background: linear-gradient(180deg, rgba(28,36,96,.92), rgba(13,17,52,.96));
  box-shadow: 0 5px 0 rgba(7,10,34,.96), 0 10px 20px rgba(3,5,20,.65), inset 0 1px 0 rgba(255,255,255,.18);
  transform: perspective(700px) translate3d(0, 0, 0);
  transition: transform .14s cubic-bezier(.2,.8,.2,1), box-shadow .14s ease, border-color .15s ease;
}
[data-testid="stMain"] .stButton button:hover {
  transform: perspective(700px) translate3d(0, -3px, 6px) rotateX(3deg);
  border-color: #4de1ff;
  box-shadow: 0 8px 0 rgba(9,14,46,.96), 0 15px 28px rgba(77,225,255,.3), inset 0 1px 0 rgba(255,255,255,.28);
}
[data-testid="stMain"] .stButton button:active {
  transform: perspective(700px) translate3d(0, 3px, 0) !important;
  box-shadow: 0 2px 0 rgba(7,10,34,.96), 0 4px 10px rgba(3,5,20,.6), inset 0 1px 0 rgba(255,255,255,.12) !important;
}
.stApp button[kind="primary"],
.stApp [data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg, #7c5cff, #e056fd 55%, #4de1ff) !important;
  color: #ffffff !important; border: none !important; font-weight: 600 !important;
  box-shadow: 0 5px 0 #3a1f8a, 0 10px 24px rgba(224,86,253,.45), inset 0 1px 0 rgba(255,255,255,.35) !important;
}
.stApp button[kind="primary"]:hover,
.stApp [data-testid="stBaseButton-primary"]:hover {
  filter: brightness(1.08);
  box-shadow: 0 8px 0 #3a1f8a, 0 16px 30px rgba(77,225,255,.55), inset 0 1px 0 rgba(255,255,255,.45) !important;
}
.stApp button[kind="primary"]:active,
.stApp [data-testid="stBaseButton-primary"]:active {
  transform: translate3d(0, 3px, 0) !important;
  box-shadow: 0 2px 0 #3a1f8a, 0 5px 12px rgba(224,86,253,.4) !important;
}

/* Quiz radio options stay readable & dark-themed */
[data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] label {
  background: rgba(14,19,52,.6); border: 1px solid rgba(130,150,255,.22);
  border-radius: 10px; padding: 6px 12px; margin: 3px 0; transition: border-color .15s;
}
[data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] label:hover {
  border-color: rgba(77,225,255,.55);
}
[data-testid="stMain"] [data-testid="stRadio"] p,
[data-testid="stMain"] [data-testid="stRadio"] span { color: #e8ecff !important; }

/* Sidebar + segmented pill mode switcher */
[data-testid="stSidebar"] {
  background: rgba(6,8,24,.84) !important; backdrop-filter: blur(10px);
  border-right: 1px solid rgba(150,160,255,.16);
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {
  background: rgba(10,13,38,.88); border: 1px solid rgba(140,155,255,.28);
  border-radius: 14px; padding: 4px; gap: 4px; width: 100%;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] {
  flex: 1; justify-content: center; border-radius: 10px; padding: 6px 8px;
  margin: 0 !important; cursor: pointer; transition: all .2s ease;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {
  display: none !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
  background: linear-gradient(135deg, #7c5cff, #ff5fc8);
  box-shadow: 0 0 14px rgba(255,95,200,.4); font-weight: 600;
}
[data-testid="stSidebar"] [data-testid="stRadio"] p { color: #eef2ff !important; font-size: .88rem; }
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
  text-align: center !important;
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

/* Expander headers & polished glass cards */
[data-testid="stExpander"] details summary, [data-testid="stExpander"] details summary * {
  color: #e8ecff !important; background: transparent !important;
}
[data-testid="stExpander"] {
  background: linear-gradient(145deg, rgba(16,21,58,.68), rgba(10,13,38,.74));
  border: 1px solid rgba(124,92,255,.32); border-radius: 16px;
}
[data-testid="stExpander"] img, [data-testid="stExpander"] video { border-radius: 12px; }

/* Compact Sources & Videos drawer inside chat bubbles */
[data-testid="stChatMessage"] [data-testid="stExpander"] {
  margin: .55rem 0 .45rem 0; border-radius: 12px;
  border: 1px solid rgba(130,155,255,.28);
  background: rgba(7,11,36,.58);
}

/* Framed NASA images inside chat bubbles & responsive sizing on small screens */
[data-testid="stChatMessage"] [data-testid="stImage"],
[data-testid="stChatMessage"] [data-testid="stImageContainer"],
[data-testid="stChatMessage"] [data-testid="stImage"] img { max-width: 100% !important; }
[data-testid="stChatMessage"] [data-testid="stImage"] img {
  height: auto !important; border-radius: 12px;
  border: 1px solid rgba(77,225,255,.38);
  box-shadow: 0 6px 22px rgba(4,8,28,.65), 0 0 16px rgba(77,225,255,.14);
}
[data-testid="stChatMessage"] [data-testid="stImageCaption"] {
  color: #b8c7ff !important; font-size: .8rem; margin-top: 4px;
}

/* Level badge on each answer */
.level-pill { display: inline-block; padding: 2px 12px; border-radius: 999px; font-size: .78rem;
  border: 1px solid rgba(160,170,255,.5);
  background: linear-gradient(90deg, rgba(124,92,255,.38), rgba(77,225,255,.26)); }
</style>
"""


def svg_uri(svg: str) -> str:
    return "data:image/svg+xml;utf8," + quote(svg)


def inject_css():
    css = CSS.replace("__RINGED__", svg_uri(RINGED_PLANET)).replace("__BLUE__", svg_uri(BLUE_PLANET))
    sky = '<div class="cosmos-sky" aria-hidden="true"><span class="shooting-star"></span><span class="shooting-star s2"></span></div>'
    st.markdown(css + sky, unsafe_allow_html=True)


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
    st.markdown("**🎚️ Same question, two very different readers**")
    labels = {
        "Beginner": ("🌱 Beginner · 4th-Grade Analogy", "cmp-beginner"),
        "Expert": ("🧠 Expert · Graduate Astrophysics", "cmp-expert"),
    }
    cols = st.columns(len(cmp))
    for col, (lvl, body) in zip(cols, cmp.items()):
        with col:
            title_lbl, accent_cls = labels.get(lvl, (f"{LEVELS[lvl]['icon']} {lvl}", ""))
            words = len(body.split())
            st.markdown(
                f'<div class="cmp-head {accent_cls}">'
                f'<span class="cmp-title">{html.escape(title_lbl)}</span>'
                f'<span class="cmp-meta">{words} words</span>'
                "</div>",
                unsafe_allow_html=True,
            )
            st.markdown(body)


def split_answer_footer(text):
    """Separate (main_body, sources_and_videos_markdown) so links live in a tidy drawer."""
    body = strip_appendix(text)
    appendix = text[len(body):].strip()
    return body, appendix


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
    body, appendix = split_answer_footer(msg["content"])
    st.markdown(body)
    if msg.get("image"):
        st.image(msg["image"]["url"], caption=msg["image"]["title"], width=380)
    if appendix:
        with st.expander("📚 NASA Sources & Further Learning", expanded=False):
            st.markdown(appendix)
    if msg.get("ok", True):
        need_quiz_btn = "quiz" not in msg
        can_compare = bool(msg.get("question") or msg.get("apod_explain"))
        need_cmp_btn = can_compare and ("compare" not in msg)
        quiz_clicked = False
        cmp_clicked = False
        if need_quiz_btn and need_cmp_btn:
            b1, b2 = st.columns(2)
            with b1:
                quiz_clicked = st.button("🧠 Quiz me on this", key=f"quizbtn_{msg['id']}", use_container_width=True)
            with b2:
                cmp_clicked = st.button(
                    "🎚️ Compare Beginner vs Expert", key=f"cmpbtn_{msg['id']}", use_container_width=True
                )
        elif need_quiz_btn:
            quiz_clicked = st.button("🧠 Quiz me on this", key=f"quizbtn_{msg['id']}")
        elif need_cmp_btn:
            cmp_clicked = st.button("🎚️ Compare Beginner vs Expert", key=f"cmpbtn_{msg['id']}")

        if quiz_clicked:
            with st.spinner("Writing a quick quiz..."):
                quiz = generate_quiz(msg["content"], msg.get("level"))
            if quiz is not None:
                msg["quiz"] = quiz
                st.rerun()
            else:
                st.caption("Couldn't put together a quiz for this one — feel free to try again.")
        if "quiz" in msg:
            render_quiz(msg["quiz"], msg["id"])

        if cmp_clicked:
            with st.spinner("Writing the same answer for two very different readers..."):
                cmp = compare_levels(msg)
            if cmp:
                msg["compare"] = cmp
                st.rerun()
            else:
                st.caption(
                    "Couldn't build the comparison right now (the free AI quota may be busy) — try again in a minute."
                )
        if "compare" in msg:
            render_compare(msg["compare"])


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


# ---------- Daily login question & streak ----------
DAILY_THEMES = (
    "neutron stars and pulsars",
    "Saturn's ring system",
    "black hole event horizons",
    "Mars's thin atmosphere and dust storms",
    "the James Webb Space Telescope's infrared mirrors",
    "Europa's subsurface ocean",
    "solar storms and Earth's auroras",
    "how astronomers detect exoplanets",
    "supernovae and heavy elements",
    "the Moon's synchronous rotation and tides",
    "Voyager 1 in interstellar space",
    "Venus's runaway greenhouse effect",
    "dark matter in galaxy rotation",
    "star formation in nebulae",
)

DAILY_QUESTION_PROMPT = (
    "Write exactly 1 engaging multiple-choice space question on the given astronomy theme, "
    "tailored STRICTLY to the requested READER LEVEL in vocabulary, tone, sentence complexity, "
    "and option phrasing. Each question needs exactly 4 short options with 1 unambiguously correct "
    "answer and a concise explanation pitched at that same reader level. "
    "Respond with ONLY valid JSON, no markdown fences, in this exact shape: "
    '{"question": "...", "options": ["...", "...", "...", "..."], "correct_index": 0, "explanation": "..."}'
)

DAILY_FALLBACK_BANK = {
    "Beginner": [
        {
            "question": "Saturn's bright rings look solid from far away, like a hula hoop. What are they really made of?",
            "options": [
                "Billions of icy snowballs and rocky chunks",
                "One giant flat ring of shiny metal",
                "Glowing rainbow clouds of hot fire",
                "Long ribbons of painted space dust",
            ],
            "correct_index": 0,
            "explanation": "Saturn's rings are made of billions of pieces of ice and rock—from tiny grains like sugar up to chunks as big as houses—all racing around Saturn together!",
        },
        {
            "question": "If you stood on Mars, why would the dusty ground under your boots look rusty red?",
            "options": [
                "Mars is covered in red flowers",
                "Iron in the Martian dirt rusted, like an old bike left in the rain",
                "The Sun paints Mars with red light",
                "Hot lava covers the whole planet today",
            ],
            "correct_index": 1,
            "explanation": "Martian rocks have lots of iron that reacted with oxygen long ago, turning into red rust dust that blows all across the planet!",
        },
        {
            "question": "A neutron star is packed super tight—like squishing a whole mountain into a sugar cube! How heavy would one teaspoon of it be?",
            "options": [
                "Lighter than a fluffy marshmallow",
                "About as heavy as a basketball",
                "As heavy as Mount Everest!",
                "The same weight as a glass of water",
            ],
            "correct_index": 2,
            "explanation": "Gravity crushes a dead giant star so tightly that just one tiny spoonful of neutron star stuff weighs billions of tons—about like a whole mountain!",
        },
    ],
    "Intermediate": [
        {
            "question": "Why does the James Webb Space Telescope observe the universe mainly in infrared light instead of visible light?",
            "options": [
                "Infrared light passes through cosmic dust clouds and reveals distant, redshifted galaxies",
                "Visible light cannot travel through the vacuum of space",
                "Infrared light moves twice as fast as visible light",
                "Gold mirrors can only reflect radio waves and X-rays",
            ],
            "correct_index": 0,
            "explanation": "As the universe expands, light from ancient galaxies stretches into longer infrared wavelengths (redshift), and infrared also peeks right through dusty star-forming nebulae.",
        },
        {
            "question": "Venus is farther from the Sun than Mercury, yet Venus's surface is hotter (around 465 °C). What causes this?",
            "options": [
                "Venus spins much faster than Earth, creating friction",
                "A thick carbon dioxide atmosphere traps heat in a runaway greenhouse effect",
                "Venus has two moons pulling on its core",
                "Solar flares only hit Venus and miss Mercury",
            ],
            "correct_index": 1,
            "explanation": "Venus's crushing carbon dioxide atmosphere—about 90 times thicker than Earth's—acts like a heavy thermal blanket, trapping infrared heat so surface temperatures stay hot enough to melt lead.",
        },
        {
            "question": "When astronomers use the transit method to find an exoplanet, what signal are they measuring?",
            "options": [
                "Radio messages beamed from the planet's surface",
                "A tiny, repeating dip in a star's brightness when a planet crosses in front of it",
                "Sparks when the planet bumps into asteroids",
                "Changes in the color of Earth's sky at sunset",
            ],
            "correct_index": 1,
            "explanation": "Like a moth flying past a porch lamp, an orbiting planet blocks a tiny fraction (often less than 1%) of its star's light each orbit, letting missions like Kepler and TESS detect it.",
        },
    ],
    "Advanced": [
        {
            "question": "Jupiter's icy moon Europa orbits far outside the Sun's warm habitable zone. What primary mechanism keeps a global liquid water ocean beneath its frozen crust?",
            "options": [
                "Tidal flexing driven by orbital resonance with Io and Ganymede",
                "Heat trapped by a dense methane greenhouse atmosphere",
                "Continuous asteroid impacts melting the surface ice",
                "Direct heating from Jupiter's visible light reflection",
            ],
            "correct_index": 0,
            "explanation": "Europa's slightly eccentric orbit—maintained by a 1:2:4 Laplace resonance with Io and Ganymede—causes Jupiter's gravity to knead Europa's interior, generating frictional tidal heat that sustains a subsurface ocean.",
        },
        {
            "question": "Why do astronomers infer that spiral galaxies are embedded within massive halos of unseen dark matter?",
            "options": [
                "Outer stars orbit nearly as fast as inner stars rather than slowing down with distance",
                "Spiral arms completely block all background quasars",
                "Galaxies emit more X-rays than visible starlight",
                "Supermassive black holes make up 80% of every galaxy's mass",
            ],
            "correct_index": 0,
            "explanation": "From visible stars and gas alone, orbital speeds at large radii should drop off roughly with distance, yet flat galactic rotation curves show far more gravitating mass extending well beyond the luminous disk.",
        },
        {
            "question": "What triggers a core-collapse (Type II) supernova in a massive star (>8 solar masses) at the end of its nuclear fusion life?",
            "options": [
                "Fusing iron absorbs energy rather than releasing it, removing outward pressure support",
                "Hydrogen fusion suddenly accelerates in the star's outer atmosphere",
                "A passing rogue planet pierces the stellar photosphere",
                "The star's magnetic field reverses polarity and ejects the core",
            ],
            "correct_index": 0,
            "explanation": "Iron-peak nuclei have the highest nuclear binding energy per nucleon, so fusion in an iron core cannot generate thermal pressure; once the core exceeds the Chandrasekhar limit (~1.4 solar masses), gravity collapses it in milliseconds.",
        },
    ],
    "Expert": [
        {
            "question": "For a non-rotating Schwarzschild black hole of mass $M$, how does the tidal acceleration across a small test body of length $L$ at the event horizon $r_s = 2GM/c^2$ scale with $M$?",
            "options": [
                "Inversely as $M^{-2}$, making horizon tidal forces weaker for supermassive black holes",
                "Linearly with $M$, so supermassive black holes spaghettify objects far outside $r_s$",
                "Independently of $M$, because surface gravity and horizon curvature are universal constants",
                "As $M^{-1/2}$, governed solely by Hawking radiation back-reaction",
            ],
            "correct_index": 0,
            "explanation": "Radial tidal acceleration scales as $\\Delta a \\sim (2GM / r^3) L$; substituting $r = r_s = 2GM/c^2$ yields $\\Delta a \\propto c^6 L / (G^2 M^2) \\propto M^{-2}$, so an observer can cross a $10^8\\,M_\\odot$ horizon with negligible tidal stress.",
        },
        {
            "question": "In transit photometry, neglecting limb darkening, the fractional flux decrement $\\Delta F / F$ combined with radial-velocity semi-amplitude $K$ allows astronomers to constrain which bulk exoplanet property?",
            "options": [
                "Mean bulk density $\\bar{\\rho}_p$, via $R_p$ from $\\Delta F/F = (R_p/R_*)^2$ and $M_p$ from $K$",
                "Atmospheric metallicity $[\\text{Fe/H}]$ without spectroscopy",
                "Internal magnetic dipole moment from transit ingress duration alone",
                "Exact core-to-mantle iron mass fraction without stellar mass priors",
            ],
            "correct_index": 0,
            "explanation": "Transit depth yields the planet-to-star radius ratio $\\Delta F/F \\approx (R_p/R_*)^2$, while Doppler RV semi-amplitude $K$ (with inclination $i \\approx 90^\\circ$ known from transit geometry) breaks the $M_p \\sin i$ degeneracy to yield true mass $M_p$ and bulk density $\\bar{\\rho}_p = 3M_p/(4\\pi R_p^3)$.",
        },
        {
            "question": "What physical mechanism sets the classical Eddington luminosity $L_{\\text{Edd}} = 4\\pi G M m_p c / \\sigma_T$ for spherical accretion onto a compact object of mass $M$?",
            "options": [
                "Outward Thomson radiation pressure on free electrons balancing inward gravitational attraction on protons",
                "Pair-production opacity $\\gamma\\gamma \\to e^+e^-$ halting neutrino cooling inside the ISCO",
                "Electron degeneracy pressure saturating at the Chandrasekhar mass limit",
                "Synchrotron self-absorption cutting off relativistic jet collimation",
            ],
            "correct_index": 0,
            "explanation": "In ionized hydrogen plasma, photons scatter off electrons via Thomson cross-section $\\sigma_T$ while electrostatic coupling drags protons of mass $m_p$; equating radiative force $L \\sigma_T / (4\\pi r^2 c)$ to gravity $GM m_p / r^2$ cancels $r^2$ and yields $L_{\\text{Edd}}$.",
        },
    ],
}


def user_today() -> dt.date:
    """Today's calendar date in the visitor's browser timezone (falls back to server date)."""
    try:
        tz_name = getattr(st.context, "timezone", None)
        if tz_name and ZoneInfo is not None:
            return dt.datetime.now(ZoneInfo(tz_name)).date()
    except Exception:
        pass
    try:
        offset = getattr(st.context, "timezone_offset", None)
        if offset is not None:
            tz = dt.timezone(dt.timedelta(minutes=-int(offset)))
            return dt.datetime.now(tz).date()
    except Exception:
        pass
    try:
        tz_date = st.query_params.get("tz_date")
        if tz_date:
            parsed = dt.date.fromisoformat(str(tz_date))
            if abs((parsed - dt.date.today()).days) <= 1:
                return parsed
    except Exception:
        pass
    return dt.date.today()


def _parse_streak_pair(raw_streak, raw_date, today):
    """Validate (streak, last_date) against today/yesterday; return (0, None) if expired or invalid."""
    if raw_streak is None or not raw_date:
        return 0, None
    try:
        count = max(0, min(3650, int(raw_streak)))
    except (TypeError, ValueError):
        return 0, None
    if count < 1:
        return 0, None
    today_iso = today.isoformat()
    yesterday_iso = (today - dt.timedelta(days=1)).isoformat()
    date_str = str(raw_date).strip()
    if date_str == today_iso:
        return count, today_iso
    if date_str == yesterday_iso:
        return count, yesterday_iso
    return 0, None


def init_daily_state():
    """Initialize or reconcile daily streak state from cookies and URL query params."""
    today = user_today()
    today_iso = today.isoformat()
    if "daily" not in st.session_state:
        st.session_state.daily = {
            "streak": 0,
            "last_date": None,
            "open": False,
            "questions": {},
            "submissions": {},
        }

    candidates = []
    try:
        candidates.append(_parse_streak_pair(st.query_params.get("streak"), st.query_params.get("last_daily"), today))
    except Exception:
        pass
    try:
        cookie_val = (getattr(st.context, "cookies", None) or {}).get("cosmos_streak")
        if cookie_val and "|" in str(cookie_val):
            c_s, c_d = str(cookie_val).split("|", 1)
            candidates.append(_parse_streak_pair(c_s, c_d, today))
    except Exception:
        pass

    d = st.session_state.daily
    cur_s, cur_d = _parse_streak_pair(d["streak"], d["last_date"], today)
    d["streak"], d["last_date"] = cur_s, cur_d

    for cand_s, cand_d in candidates:
        if cand_s > d["streak"] or (
            cand_s == d["streak"] and cand_s > 0 and cand_d == today_iso and d["last_date"] != today_iso
        ):
            d["streak"], d["last_date"] = cand_s, cand_d

    if d["streak"] > 0 and d["last_date"]:
        try:
            if (
                st.query_params.get("streak") != str(d["streak"])
                or st.query_params.get("last_daily") != d["last_date"]
            ):
                st.query_params["streak"] = str(d["streak"])
                st.query_params["last_daily"] = d["last_date"]
        except Exception:
            pass


def daily_claimed_today() -> bool:
    return st.session_state.daily.get("last_date") == user_today().isoformat()


def claim_daily_streak():
    """Award today's daily login streak (+1 at most once per calendar day, right or wrong)."""
    d = st.session_state.daily
    today = user_today()
    today_iso = today.isoformat()
    yesterday_iso = (today - dt.timedelta(days=1)).isoformat()
    if d["last_date"] != today_iso:
        d["streak"] = (d["streak"] + 1) if d["last_date"] == yesterday_iso else 1
        d["last_date"] = today_iso
        try:
            st.query_params["streak"] = str(d["streak"])
            st.query_params["last_daily"] = today_iso
        except Exception:
            pass


def sync_daily_storage():
    """Mirror active streak to browser localStorage + cookies, and auto-restore on bare-URL visits."""
    d = st.session_state.daily
    payload = json.dumps({"streak": int(d["streak"]), "last_date": d["last_date"] or ""})
    components.html(
        f"""<script>
(function() {{
  try {{
    const py = {payload};
    const pad = n => String(n).padStart(2, "0");
    const fmt = t => t.getFullYear() + "-" + pad(t.getMonth() + 1) + "-" + pad(t.getDate());
    const now = new Date();
    const bToday = fmt(now);
    const yest = new Date(now.getFullYear(), now.getMonth(), now.getDate() - 1);
    const bYesterday = fmt(yest);
    const validDate = s => (s === bToday || s === bYesterday);

    let saved = null;
    const raw = window.localStorage.getItem("cosmos_daily_v1");
    if (raw) {{
      const parsed = JSON.parse(raw);
      if (parsed && Number(parsed.streak) >= 1 && validDate(parsed.last_daily)) {{
        saved = {{ streak: Math.min(3650, Math.floor(Number(parsed.streak))), last_daily: parsed.last_daily }};
      }}
    }}

    const writeCookie = (s, dtStr) => {{
      const sec = window.location.protocol === "https:" ? "; Secure" : "";
      const c = "cosmos_streak=" + s + "|" + dtStr + "; max-age=31536000; path=/; SameSite=Lax" + sec;
      document.cookie = c;
      try {{ window.parent.document.cookie = c; }} catch (e) {{}}
    }};

    const pyValid = py.streak >= 1 && validDate(py.last_date);
    const pyNewer = pyValid && (!saved || py.streak > saved.streak || (py.streak === saved.streak && py.last_date === bToday));

    if (pyNewer) {{
      window.localStorage.setItem("cosmos_daily_v1", JSON.stringify({{ streak: py.streak, last_daily: py.last_date }}));
      writeCookie(py.streak, py.last_date);
      window.sessionStorage.removeItem("cosmos_streak_restored");
    }} else if (saved && (!pyValid || saved.streak > py.streak || (saved.streak === py.streak && saved.last_daily === bToday && py.last_date !== bToday))) {{
      writeCookie(saved.streak, saved.last_daily);
      if (!window.sessionStorage.getItem("cosmos_streak_restored")) {{
        window.sessionStorage.setItem("cosmos_streak_restored", "1");
        const u = new URL(window.parent.location.href);
        if (u.searchParams.get("streak") !== String(saved.streak) || u.searchParams.get("last_daily") !== saved.last_daily) {{
          u.searchParams.set("streak", String(saved.streak));
          u.searchParams.set("last_daily", saved.last_daily);
          u.searchParams.set("tz_date", bToday);
          window.parent.location.replace(u.toString());
        }}
      }}
    }}
    const pWin = window.parent;
    const pDoc = pWin && pWin.document;
    if (pDoc && !pDoc.__cosmos3dBound && !(pWin.matchMedia && pWin.matchMedia("(prefers-reduced-motion: reduce)").matches)) {{
      pDoc.__cosmos3dBound = true;
      const root = pDoc.documentElement;
      const SEL = ".hero-card, .onboard-step, .gauge-card, .dossier-card, .daily-card";
      let activeCard = null;
      let raf = 0;
      pDoc.addEventListener("pointermove", (ev) => {{
        if (raf) return;
        raf = pWin.requestAnimationFrame(() => {{
          raf = 0;
          const nx = (ev.clientX / Math.max(1, pWin.innerWidth)) * 2 - 1;
          const ny = (ev.clientY / Math.max(1, pWin.innerHeight)) * 2 - 1;
          root.style.setProperty("--mx", nx.toFixed(3));
          root.style.setProperty("--my", ny.toFixed(3));
          const card = ev.target && ev.target.closest ? ev.target.closest(SEL) : null;
          if (activeCard && activeCard !== card) {{
            activeCard.style.setProperty("--rx", "0deg");
            activeCard.style.setProperty("--ry", "0deg");
            activeCard.style.setProperty("--glare-op", "0");
          }}
          activeCard = card;
          if (card) {{
            const r = card.getBoundingClientRect();
            if (r.width > 0 && r.height > 0) {{
              const px = (ev.clientX - r.left) / r.width;
              const py = (ev.clientY - r.top) / r.height;
              const maxDeg = r.width > 520 ? 2.6 : 6.5;
              const rx = ((0.5 - py) * maxDeg * 2).toFixed(2);
              const ry = ((px - 0.5) * maxDeg * 2).toFixed(2);
              card.style.setProperty("--rx", rx + "deg");
              card.style.setProperty("--ry", ry + "deg");
              card.style.setProperty("--gx", (px * 100).toFixed(1) + "%");
              card.style.setProperty("--gy", (py * 100).toFixed(1) + "%");
              card.style.setProperty("--glare-op", "1");
            }}
          }}
        }});
      }}, {{ passive: true }});
      pDoc.addEventListener("pointerleave", () => {{
        root.style.setProperty("--mx", "0");
        root.style.setProperty("--my", "0");
        if (activeCard) {{
          activeCard.style.setProperty("--rx", "0deg");
          activeCard.style.setProperty("--ry", "0deg");
          activeCard.style.setProperty("--glare-op", "0");
          activeCard = null;
        }}
      }});
    }}
  }} catch (e) {{}}
}})();
</script>""",
        height=0,
    )


def get_daily_question(level):
    """Return today's multiple-choice space question tailored to `level` (cached per date+level)."""
    today = user_today()
    cache_key = f"{today.isoformat()}:{level}"
    cached = st.session_state.daily["questions"].get(cache_key)
    if cached:
        return cached

    theme = DAILY_THEMES[today.toordinal() % len(DAILY_THEMES)]
    question_obj = None
    if API_KEY and MODEL:
        client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": DAILY_QUESTION_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"Astronomy theme for today ({today.isoformat()}): {theme}\n\n"
                            f"READER LEVEL: {level}\n{LEVELS[level]['rules']}\n"
                            "(Apply the reader level strictly to the question, options, and explanation, "
                            "and return ONLY the JSON object.)"
                        ),
                    },
                ],
                max_tokens=700,
                temperature=LEVELS[level]["temperature"],
            )
            raw = (resp.choices[0].message.content or "").strip()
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
            if isinstance(data, dict) and isinstance(data.get("questions"), list) and data["questions"]:
                data = data["questions"][0]
            validated = validate_quiz([data]) if isinstance(data, dict) else None
            if validated:
                question_obj = validated[0]
        except Exception:
            question_obj = None

    if question_obj is None:
        bank = DAILY_FALLBACK_BANK.get(level, DAILY_FALLBACK_BANK["Intermediate"])
        question_obj = bank[today.toordinal() % len(bank)]

    st.session_state.daily["questions"][cache_key] = question_obj
    return question_obj


def render_daily_challenge(level, show_closed_banner=True):
    """Render the clickable Daily Login Question banner or active level-matched question card."""
    d = st.session_state.daily
    today_iso = user_today().isoformat()
    claimed = daily_claimed_today()
    sub_key = f"{today_iso}:{level}"

    if not d["open"]:
        if not show_closed_banner:
            return
        if not claimed:
            if st.button(
                f"🔥 Daily Login Question ({LEVELS[level]['icon']} {level}) — Answer right or wrong to earn today's streak!",
                key="daily_open_main",
                use_container_width=True,
            ):
                d["open"] = True
                st.rerun()
        else:
            s_cnt = d["streak"]
            if st.button(
                f"✅ Daily Login Question Complete · 🔥 {s_cnt}-day streak — View question",
                key="daily_view_main",
                use_container_width=True,
            ):
                d["open"] = True
                st.rerun()
        return

    s_cnt = d["streak"]
    st.markdown(
        '<div class="daily-card">'
        '<div class="daily-head">'
        '<span class="daily-title">🔥 Daily Cosmic Login Question</span>'
        f'<span class="level-pill">{LEVELS[level]["icon"]} {html.escape(level)} · 🔥 {s_cnt}-day streak</span>'
        "</div>"
        f'<div class="streak-sub" style="margin-top:6px;">Tailored to your <strong>{html.escape(level)}</strong> '
        "reading level — right or wrong, submitting an answer locks in today's daily streak!</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    with st.spinner(f"✨ Preparing today's {level} cosmic question..."):
        q = get_daily_question(level)

    sub = d["submissions"].get(sub_key)
    prev_idx = q["options"].index(sub["selected"]) if sub and sub["selected"] in q["options"] else None
    choice = st.radio(
        q["question"],
        q["options"],
        index=prev_idx,
        key=f"daily_radio_{sub_key}",
        disabled=sub is not None,
    )

    c1, c2 = st.columns([2, 1])
    with c1:
        submit_lbl = "✅ Submit Answer & Claim Streak" if not claimed else "✅ Check Answer"
        submit_clicked = st.button(
            submit_lbl,
            key=f"daily_submit_{sub_key}",
            type="primary",
            disabled=sub is not None,
            use_container_width=True,
        )
    with c2:
        if st.button("✕ Hide", key="daily_close_main", use_container_width=True):
            d["open"] = False
            st.rerun()

    if submit_clicked:
        if choice is None:
            st.warning("Pick any option first — even a wild guess earns your daily streak!")
        else:
            is_correct = choice == q["options"][q["correct_index"]]
            d["submissions"][sub_key] = {"selected": choice, "correct": is_correct}
            claim_daily_streak()
            log_topics(q["question"])
            st.rerun()

    if sub is not None:
        new_cnt = d["streak"]
        st.markdown(
            f"**🔥 Daily streak active: {new_cnt} day{'s' if new_cnt != 1 else ''}!** "
            "*(Earned for answering today's login question.)*"
        )
        correct_text = q["options"][q["correct_index"]]
        if sub["correct"]:
            st.success(f"🎉 Spot on! {q['explanation']}")
        else:
            st.info(
                f"💡 Good try — your daily streak still counts! The correct answer was **{correct_text}**. "
                f"{q['explanation']}"
            )
        st.caption(
            "Tip: Switch **Reading level** in the sidebar to see how today's daily question adapts across "
            "Beginner, Intermediate, Advanced, and Expert."
        )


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


def render_phase_stepper(phase, turn):
    """Render a 5-stage horizontal Mission Control trajectory bar."""
    idx = MISSION_PHASES.index(phase) if phase in MISSION_PHASES else 0
    short_names = ["01 Launch", "02 Cruise", "03 Mars EDL", "04 Surface", "05 Return"]
    nodes = []
    for i, label in enumerate(short_names):
        if i < idx:
            nodes.append(f'<div class="phase-node is-done">✓ {html.escape(label)}</div>')
        elif i == idx:
            nodes.append(f'<div class="phase-node is-active">● {html.escape(label)}</div>')
        else:
            nodes.append(f'<div class="phase-node">{html.escape(label)}</div>')
    nodes.append(f'<div class="phase-turn">TURN {turn}/{MISSION_MAX_TURNS}</div>')
    st.markdown('<div class="phase-track">' + "".join(nodes) + "</div>", unsafe_allow_html=True)


def render_ship_gauges(status, last_delta):
    """Render color-coded Ares-VII telemetry gauges with turn deltas."""
    cards = []
    for stat_key, stat_label in MISSION_STATS.items():
        val = max(0, min(100, int(status.get(stat_key, 0))))
        d = last_delta.get(stat_key, 0) if last_delta else 0
        delta_html = ""
        if d > 0:
            delta_html = f'<span class="delta-pos">+{d}%</span>'
        elif d < 0:
            delta_html = f'<span class="delta-neg">{d}%</span>'
        fill_cls = "fill-good" if val > 60 else ("fill-warn" if val > 25 else "fill-crit")
        cards.append(
            '<div class="gauge-card">'
            f'<div class="gauge-top"><span>{html.escape(stat_label)}</span>{delta_html}</div>'
            f'<div class="gauge-val">{val}%</div>'
            f'<div class="gauge-bar"><div class="gauge-fill {fill_cls}" style="width:{val}%"></div></div>'
            "</div>"
        )
    st.markdown('<div class="gauge-grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)


def render_mission(level):
    """Render the Mission Control interactive Mars mission view."""
    mission = st.session_state.mission
    s_days = st.session_state.daily["streak"]
    claimed_now = daily_claimed_today()
    streak_tag = f"🔥 STREAK · {s_days} DAY{'S' if s_days != 1 else ''}{' ✓' if claimed_now else ''}"
    st.markdown(
        '<div class="hero-card">'
        '<div class="hero-layout"><div class="hero-copy">'
        '<div class="telemetry-bar">'
        '<span class="tele-pill"><span class="tele-dot"></span>HOUSTON LINK · ACTIVE</span>'
        '<span class="tele-pill">MISSION · ARES-VII CREWED MARS</span>'
        f'<span class="tele-pill">COMMS LEVEL · {html.escape(level.upper())}</span>'
        f'<span class="tele-pill">{html.escape(streak_tag)}</span>'
        "</div>"
        '<div class="hero-title">🛰️ <span class="grad">Mission Control</span></div>'
        '<p class="hero-sub">Command a crewed expedition to Mars. Every directive alters your ship and crew.</p>'
        "</div>" + HOLO_ORB_HTML + "</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    render_daily_challenge(level, show_closed_banner=False)

    if not mission["active"] and not mission["log"]:
        st.markdown(
            '<div class="dossier-card">'
            '<div class="dossier-title">📋 Ares-VII Pre-Launch Mission Dossier</div>'
            '<div class="dossier-text">'
            "You are Mission Commander guiding a crewed spacecraft across 5 mission phases: "
            "<strong>01 Launch</strong> → <strong>02 Cruise</strong> → <strong>03 Mars EDL</strong> → "
            "<strong>04 Surface Ops</strong> → <strong>05 Return Home</strong>. "
            "Monitor four life-critical systems (⛽ Fuel 100%, 🫁 Oxygen 100%, 🛡️ Hull 100%, 🙂 Morale 80%). "
            "If any system hits 0%, Houston terminates the mission."
            "</div>"
            '<div class="dossier-tip">'
            "💡 <strong>Commander\'s freedom:</strong> Pick one of Flight\'s 3 tactical options each turn, "
            "or type any custom order—even an impossible one—into the radio console below to see how Flight responds."
            "</div>"
            "</div>",
            unsafe_allow_html=True,
        )
        if mission["error"]:
            st.error(mission["error"])
        if st.button("🚀 Begin mission", type="primary", key="mission_begin"):
            with st.spinner("📡 Establishing link with Flight..."):
                mission_turn(MISSION_BEGIN_ACTION, level)
            st.rerun()
        return

    render_phase_stepper(mission["phase"], mission["turn"])

    last_delta = next(
        (e["delta"] for e in reversed(mission["log"]) if e["role"] == "assistant" and e.get("delta")),
        {},
    )
    render_ship_gauges(mission["status"], last_delta)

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
                    st.markdown(
                        f'<div class="science-callout">🔬 <strong>SPACEFLIGHT SCIENCE:</strong> '
                        f'{html.escape(entry["science_note"])}</div>',
                        unsafe_allow_html=True,
                    )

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

    st.markdown(
        '<div class="hud-mono" style="margin:.6rem 0 .35rem 0;color:#9aa8ff;font-size:.82rem;">'
        "⚡ SELECT TACTICAL DIRECTIVE — OR RADIO A CUSTOM COMMAND BELOW"
        "</div>",
        unsafe_allow_html=True,
    )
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
    if "daily" in st.session_state and st.session_state.daily.get("streak", 0) > 0:
        payload["daily_streak"] = {
            "streak": st.session_state.daily["streak"],
            "last_date": st.session_state.daily["last_date"],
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
        raw_bytes = f.getvalue()
        chat = parse_chat_file(raw_bytes)
    except ValueError as e:
        st.session_state.upload_error = str(e)
        return
    try:
        ds = json.loads(raw_bytes.decode("utf-8")).get("daily_streak")
        if isinstance(ds, dict) and "daily" in st.session_state:
            cand_s, cand_d = _parse_streak_pair(ds.get("streak"), ds.get("last_date"), user_today())
            if cand_s > st.session_state.daily["streak"]:
                st.session_state.daily["streak"] = cand_s
                st.session_state.daily["last_date"] = cand_d
    except Exception:
        pass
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

init_daily_state()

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

    d_state = st.session_state.daily
    claimed_now = daily_claimed_today()
    s_days = d_state["streak"]
    status_txt = "✅ Claimed today!" if claimed_now else "🎯 Answer today's question for +1!"
    st.markdown(
        '<div class="streak-box">'
        f'<div class="streak-num">🔥 {s_days}-Day Streak</div>'
        f'<div class="streak-sub">{html.escape(status_txt)}</div>'
        "</div>",
        unsafe_allow_html=True,
    )
    btn_lbl = "✕ Hide Daily Question" if d_state["open"] else f"🎯 Daily Question ({level})"
    if st.button(
        btn_lbl,
        key="sidebar_daily_btn",
        type="secondary" if (claimed_now or d_state["open"]) else "primary",
    ):
        d_state["open"] = not d_state["open"]
        st.rerun()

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

    sync_daily_storage()

if mode == "🛰️ Mission Control":
    render_mission(level)
    st.stop()

s_days = st.session_state.daily["streak"]
claimed_now = daily_claimed_today()
streak_tag = f"🔥 STREAK · {s_days} DAY{'S' if s_days != 1 else ''}{' ✓' if claimed_now else ''}"
st.markdown(
    '<div class="hero-card">'
    '<div class="hero-layout"><div class="hero-copy">'
    '<div class="telemetry-bar">'
    '<span class="tele-pill"><span class="tele-dot"></span>NASA ARCHIVE · ONLINE</span>'
    f'<span class="tele-pill">🎚️ LEVEL · {html.escape(level.upper())}</span>'
    f'<span class="tele-pill">{html.escape(streak_tag)}</span>'
    '<span class="tele-pill">OBSERVATORY v3.4</span>'
    "</div>"
    '<div class="hero-title">🚀 <span class="grad">Ask the Cosmos</span></div>'
    '<p class="hero-sub">Real NASA archives &amp; live space telemetry, rewritten on the fly for your exact reading level.</p>'
    "</div>" + HOLO_ORB_HTML + "</div>"
    "</div>",
    unsafe_allow_html=True,
)

render_daily_challenge(level, show_closed_banner=True)

explain_apod_clicked = False
apod, apod_error = load_apod()
with st.expander("📸 Today's NASA Picture of the Day", expanded=apod is None):
    if apod:
        st.markdown('<span class="level-pill">📡 Official NASA APOD Feed</span>', unsafe_allow_html=True)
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
welcome_clicked = None

if not chat["messages"]:
    st.markdown(
        '<div class="onboard-grid">'
        '<div class="onboard-step">'
        '<div class="onboard-title">🎚️ 1. Adaptive Depth</div>'
        '<div class="onboard-desc">Switch from a 10-year-old\'s playful analogy to graduate-level equations.</div>'
        "</div>"
        '<div class="onboard-step">'
        '<div class="onboard-title">📡 2. Live NASA Grounding</div>'
        '<div class="onboard-desc">Every answer pulls from NASA\'s Image Library, APOD, NeoWs asteroids, or Exoplanet Archive.</div>'
        "</div>"
        '<div class="onboard-step">'
        '<div class="onboard-title">🧪 3. Compare &amp; Verify</div>'
        '<div class="onboard-desc">Compare Beginner vs Expert side by side, take a 3-question quiz, or test false premises.</div>'
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown("#### ✨ Quick-launch an inquiry")
    cols = st.columns(2)
    for i, (tag, q) in enumerate(FEATURED_LAUNCHES):
        with cols[i % 2]:
            if st.button(f"{tag}\n\n{q}", key=f"welcome_q_{i}", use_container_width=True):
                welcome_clicked = q

for m in chat["messages"]:
    with st.chat_message(m["role"], avatar=AVATARS[m["role"]]):
        render(m)

prompt = st.chat_input("Launch a question into the cosmos... 🚀") or clicked or welcome_clicked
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
