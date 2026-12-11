# Ask the Cosmos

A space tutor chatbot. For each question it searches NASA's public Image & Video Library,
gives the results to an LLM as reference material, and answers at the reader's chosen level
with links back to the NASA sources.

Settings (Streamlit secrets): `LLM_API_KEY`, `LLM_MODEL`, `LLM_BASE_URL`, `NASA_API_KEY`.

## 🔥 Daily login question & streak

Click **🎯 Daily Question** in the sidebar (or the **🔥 Daily Login Question** banner at the top of Tutor mode) to answer today's space multiple-choice question tailored to your chosen reading level (`Beginner`, `Intermediate`, `Advanced`, or `Expert`), with a curated level-matched fallback bank if the AI quota is busy. Submitting any answer—right or wrong—locks in today's daily streak (`+1` per calendar day in your browser's local timezone) and persists it across visits via browser `localStorage`, cookies, URL query parameters, and downloaded chat files.

## ✨ Explain today's NASA picture & 🎚️ Compare levels

- **✨ Explain this picture at my level** (inside *Today's NASA picture*): sends today's NASA Astronomy Picture of the Day (APOD) to the tutor at your selected reading level and adds it to the chat, so you can quiz yourself on it or save the conversation.
- **🎚️ Compare Beginner vs Expert** (on any answer): generates and displays the same question answered for both a 10-year-old (`Beginner`) and a graduate-level reader (`Expert`) side by side, with word counts, making it easy to see how reading levels change the AI's output. This makes up to 2 extra LLM calls, so on a busy free-tier quota it may hit a rate limit and show a friendly retry message.

## 🛰️ Mission Control mode

Switch to **Mission Control** in the sidebar to play an interactive Mars mission text adventure where the AI acts as NASA's Flight Director (`FLIGHT`). Each turn, you respond via one of three choices or a free-form command across five phases (`Launch`, `Cruise to Mars`, `Mars Arrival (EDL)`, `Surface Operations`, `Return Home`) while tracking four ship meters (`Fuel`, `Oxygen`, `Hull`, `Crew morale`).

Documented edge cases:
- **Impossible or unsafe actions** (e.g., flying faster than light or opening the airlock to cool off): Flight refuses in character and applies realistic consequences rather than letting the action succeed.
- **Off-topic input**: Flight stays in character and steers the commander back to the mission.
- **Garbled model JSON**: If a reply cannot be parsed or validated, a friendly error is shown and the mission state is left unchanged so you can retry.
- **Zeroed meters**: If any status meter reaches `0%`, Python immediately ends the mission in failure.
- **12-turn cap**: If the mission reaches 12 turns with all meters above `0%`, the mission ends in success.
