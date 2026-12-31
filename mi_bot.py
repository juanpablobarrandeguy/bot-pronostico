"""Bot de pronóstico para los torneos FutureEval y MiniBench de Metaculus.

    uv run python mi_bot.py verificar   revisa las claves y los modelos; no pronostica
    uv run python mi_bot.py ensayo      pronostica 1 pregunta de prueba y NO publica
    uv run python mi_bot.py prueba      publica en el área de pruebas de Metaculus
    uv run python mi_bot.py torneo      publica en el torneo y en MiniBench (lo que corre solo)

Parte de la plantilla oficial (main.py, licencia MIT). Cambia el modelo (Gemini gratis),
la búsqueda de noticias y la forma de leer la respuesta."""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import re
import sys
from datetime import datetime

import dotenv

dotenv.load_dotenv()

from main import SpringTemplateBot2027  # noqa: E402  (también silencia avisos de librerías)
from forecasting_tools import (  # noqa: E402
    BinaryQuestion,
    ForecastReport,
    MetaculusClient,
    MetaculusQuestion,
    ReasonedPrediction,
    clean_indents,
)
from gemini import MODELOS, MODELOS_BUSQUEDA, LlmGemini, SinCupo, gemini  # noqa: E402

log = logging.getLogger("mi_bot")
PRONOSTICOS = int(os.getenv("PRONOSTICOS_POR_PREGUNTA") or 3)
MAXIMO = int(os.getenv("MAX_PREGUNTAS_POR_CORRIDA") or 8)
PROBABILIDAD = re.compile(r"probability\W{0,6}(\d{1,3}(?:\.\d+)?)\s*%", re.I)


def leer_probabilidad(texto: str) -> float | None:
    """La última 'Probability: ZZ%' del texto, entre 0,01 y 0,99."""
    v = [float(x) for x in PROBABILIDAD.findall(texto)]
    return min(0.99, max(0.01, v[-1] / 100)) if v and v[-1] <= 100 else None


class MiBot(SpringTemplateBot2027):
    _concurrency_limiter = asyncio.Semaphore(1)
    _structure_output_validation_samples = 1  # menos llamadas: entra en el cupo gratis

    async def run_research(self, question: MetaculusQuestion) -> str:
        pedido = clean_indents(
            f"""
            You are a research assistant to a superforecaster. Today is {datetime.now():%Y-%m-%d}.
            Search the web and report only what helps to answer the question below. Do not give a forecast.
            Cover: current status, dated key events of the last weeks, base rates or historical frequency,
            scheduled events before the deadline, and what experts or markets expect. Give dates and numbers.
            Say plainly what you could not find.

            Question: {question.question_text}

            Resolution criteria: {question.resolution_criteria}

            {question.fine_print or ""}
            """
        )
        async with self._concurrency_limiter:
            try:
                texto, fuentes = await gemini.pedir(pedido, MODELOS_BUSQUEDA, buscar=True, temperatura=0)
            except SinCupo as e:
                log.warning("Sin búsqueda para %s (%s)", question.page_url, e)
                return "No live search was available for this question. Rely on base rates and the background text, and widen your uncertainty."
        return texto + ("\n\nSources:\n" + "\n".join(f"- {f}" for f in fuentes[:12]) if fuentes else "")

    async def _binary_prompt_to_forecast(self, question: BinaryQuestion, prompt: str) -> ReasonedPrediction[float]:
        razon = await self.get_llm("default", "llm").invoke(prompt)
        p = leer_probabilidad(razon)
        if p is None:
            raise ValueError("La respuesta no trae 'Probability: ZZ%'")
        return ReasonedPrediction(prediction_value=p, reasoning=razon)


def crear_bot(publicar: bool, repetir: bool = False) -> MiBot:
    return MiBot(
        research_reports_per_question=1,
        predictions_per_research_report=PRONOSTICOS,
        enable_summarize_research=False,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=publicar,
        skip_previously_forecasted_questions=not repetir,
        extra_metadata_in_explanation=True,
        llms={
            "default": LlmGemini(MODELOS, miradas=True),
            "parser": LlmGemini(list(reversed(MODELOS)), temperatura=0),
            "summarizer": LlmGemini(list(reversed(MODELOS)), temperatura=0),
            "researcher": "gemini-con-busqueda",
        },
    )


def buscar_preguntas(torneos: list, tope: int, repetir: bool) -> list[MetaculusQuestion]:
    cliente, salida = MetaculusClient(), []
    for t in torneos:
        abiertas = cliente.get_all_open_questions_from_tournament(t)
        nuevas = [q for q in abiertas if repetir or not q.already_forecasted]
        print(f"{t}: {len(abiertas)} abiertas, {len(nuevas)} sin pronosticar")
        salida += nuevas
    # Primero las que cierran antes, por si el cupo no alcanza para todas.
    salida.sort(key=lambda q: q.close_time.timestamp() if q.close_time else float("inf"))
    return salida[:tope]


def verificar() -> int:
    mal = 0
    try:
        hay = gemini.modelos_disponibles()
        for grupo, modelos in (("pronóstico", MODELOS), ("búsqueda", MODELOS_BUSQUEDA)):
            sirven = [m for m in modelos if m in hay]
            print(f"{'OK  ' if sirven else 'MAL '} Modelos de {grupo}: {', '.join(sirven) or 'ninguno de los configurados existe'}")
            mal += not sirven
        if mal:
            print("     Disponibles:", ", ".join(m for m in hay if "flash" in m))
        for buscar, modelos in ((False, MODELOS), (True, MODELOS_BUSQUEDA)):
            nombre = "Búsqueda en Google" if buscar else "Respuesta de Gemini"
            try:
                texto, fuentes = asyncio.run(gemini.pedir("What is today's top world news headline? One line.", modelos, buscar=buscar))
                print(f"OK   {nombre}: {texto[:80]}" + (f" ({len(fuentes)} fuentes)" if buscar else ""))
            except SinCupo as e:
                print(f"MAL  {nombre}: {e}")
                mal += 1
            gemini._traba = asyncio.Lock()
    except (SinCupo, KeyError) as e:
        print("MAL  Gemini:", "falta GEMINI_API_KEY" if isinstance(e, KeyError) else e)
        mal += 1
    try:
        print("OK   Metaculus: cuenta", MetaculusClient().get_current_user_id())
    except Exception as e:
        print(f"MAL  Metaculus: {type(e).__name__}. Revisá METACULUS_TOKEN (tiene que ser el de la cuenta bot).")
        mal += 1
    print("\nTodo listo." if not mal else f"\nHay {mal} cosa(s) para corregir.")
    return 1 if mal else 0


def correr(modo: str) -> int:
    faltan = [k for k in ("METACULUS_TOKEN", "GEMINI_API_KEY") if not (os.getenv(k) or "").strip()]
    if faltan:
        print("Falta configurar:", ", ".join(faltan))
        return 1
    en_torneo = modo == "torneo"
    torneos = [MetaculusClient.CURRENT_AI_COMPETITION_ID, MetaculusClient.CURRENT_MINIBENCH_ID] if en_torneo else ["bot-testing-area"]
    preguntas = buscar_preguntas(torneos, 1 if modo == "ensayo" else MAXIMO, repetir=not en_torneo)
    if not preguntas:
        print("No hay preguntas nuevas para pronosticar.")
        return 0
    bot = crear_bot(publicar=modo != "ensayo", repetir=not en_torneo)
    informes = asyncio.run(bot.forecast_questions(preguntas, return_exceptions=True))
    bien = [r for r in informes if isinstance(r, ForecastReport)]
    print(f"\n{len(bien)} de {len(informes)} preguntas {'publicadas' if modo != 'ensayo' else 'pronosticadas sin publicar'}; {gemini.llamadas} llamadas a Gemini.")
    for r in informes:
        if isinstance(r, ForecastReport):
            print(f"  OK   {r.question.page_url} -> {r.make_readable_prediction(r.prediction).strip()[:160]}")
        else:
            print(f"  MAL  {type(r).__name__}: {str(r)[:200]}")
    return 0 if bien else 1  # si fallan todas, GitHub avisa por mail


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    a = argparse.ArgumentParser(description="Bot de pronóstico para Metaculus")
    a.add_argument("modo", choices=["verificar", "ensayo", "prueba", "torneo"])
    modo = a.parse_args().modo
    sys.exit(verificar() if modo == "verificar" else correr(modo))
