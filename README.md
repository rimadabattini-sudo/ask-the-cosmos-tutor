# Ask the Cosmos
A space tutor chatbot. For each question it searches NASA's public Image & Video Library,
gives the results to an LLM as reference material, and answers at the reader's chosen level
with links back to the NASA sources.

Settings (Streamlit secrets): `LLM_API_KEY`, `LLM_MODEL`, `LLM_BASE_URL`, `NASA_API_KEY`.

## 🛰️ Mission Control mode
Switch to **Mission Control** in the sidebar to play an interactive Mars mission text adventure where the AI acts as NASA's Flight Director (`FLIGHT`). Each turn, you respond via one of three choices or a free-form command across five phases (`Launch`, `Cruise to Mars`, `Mars Arrival (EDL)`, `Surface Operations`, `Return Home`) while tracking four ship meters (`Fuel`, `Oxygen`, `Hull`, `Crew morale`).
Documented edge cases:
- **Impossible or unsafe actions** (e.g., flying faster than light or opening the airlock to cool off): Flight refuses in character and applies realistic consequences rather than letting the action succeed.
- **Off-topic input**: Flight stays in character and steers the commander back to the mission.
- **Garbled model JSON**: If a reply cannot be parsed or validated, a friendly error is shown and the mission state is left unchanged so you can retry.
- **Zeroed meters**: If any status meter reaches `0%`, Python immediately ends the mission in failure.
- **12-turn cap**: If the mission reaches 12 turns with all meters above `0%`, the mission ends in success.
