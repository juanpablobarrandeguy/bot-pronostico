# bot-pronostico

Forecasting bot for the Metaculus FutureEval and MiniBench tournaments. It researches each question with Gemini and Google Search, runs three forecasts from different starting views (outside, inside, skeptic) and submits the median.

Built on the official [metac-bot-template](https://github.com/Metaculus/metac-bot-template) (MIT). `main.py`, `bot_helpers.py` and `integrations/` come from it unchanged.

```bash
cp claves-ejemplo.txt .env      # METACULUS_TOKEN and GEMINI_API_KEY
uv sync --locked --no-dev
uv run python mi_bot.py verificar   # check keys and models
uv run python mi_bot.py ensayo      # one question, nothing published
uv run python mi_bot.py prueba      # publish in the testing area
uv run python mi_bot.py torneo      # live tournaments
uv run python -m unittest discover tests
```
