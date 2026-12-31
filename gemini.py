"""Cliente chico de Gemini: prueba varios modelos en orden, respeta el ritmo del
plan gratuito y puede buscar en Google. La clave viaja en un encabezado, nunca en la URL."""
from __future__ import annotations

import asyncio
import itertools
import logging
import os
import re
import time

import requests
from forecasting_tools import GeneralLlm

log = logging.getLogger("gemini")
BASE = os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta")


def lista(nombre: str, defecto: str) -> list[str]:
    return [m.strip() for m in (os.getenv(nombre) or defecto).split(",") if m.strip()]


# Se cambian con variables de entorno, sin tocar el código.
MODELOS = lista("GEMINI_MODELOS", "gemini-3.5-flash,gemini-3-flash-preview,gemini-2.5-flash")
MODELOS_BUSQUEDA = lista("GEMINI_MODELOS_BUSQUEDA", "gemini-2.5-flash,gemini-2.5-flash-lite")
PAUSA = float(os.getenv("GEMINI_PAUSA_SEGUNDOS") or 7)


class SinCupo(RuntimeError):
    """Ningún modelo respondió (cupo diario agotado, clave inválida o modelos dados de baja)."""


class Gemini:
    def __init__(self) -> None:
        self._traba = asyncio.Lock()
        self._ultima = 0.0
        self.no_existen: set[str] = set()
        self.agotados: set[tuple[str, bool]] = set()
        self.llamadas = 0

    @staticmethod
    def _encabezados() -> dict[str, str]:
        return {"x-goog-api-key": os.environ["GEMINI_API_KEY"].strip()}

    def modelos_disponibles(self) -> list[str]:
        r = requests.get(f"{BASE}/models?pageSize=1000", headers=self._encabezados(), timeout=30)
        if r.status_code != 200:
            raise SinCupo(f"Gemini rechazó la clave (HTTP {r.status_code}): {r.text[:200]}")
        return [
            m["name"].removeprefix("models/")
            for m in r.json().get("models", [])
            if "generateContent" in m.get("supportedGenerationMethods", [])
        ]

    async def _post(self, modelo: str, cuerpo: dict, buscar: bool) -> requests.Response | None:
        """None si, mientras esperaba su turno, otra llamada descubrió que este modelo no responde."""
        async with self._traba:  # una llamada por vez, con pausa
            if modelo in self.no_existen or (modelo, buscar) in self.agotados:
                return None
            espera = PAUSA - (time.monotonic() - self._ultima)
            if espera > 0:
                await asyncio.sleep(espera)
            try:
                self.llamadas += 1
                r = await asyncio.to_thread(
                    requests.post,
                    f"{BASE}/models/{modelo}:generateContent",
                    headers=self._encabezados(),
                    json=cuerpo,
                    timeout=180,
                )
                if r.status_code == 404:
                    self.no_existen.add(modelo)
                elif r.status_code == 429 and ("PerDay" in r.text or self._demora(r) > 90):
                    self.agotados.add((modelo, buscar))
                return r
            finally:
                self._ultima = time.monotonic()

    async def pedir(
        self, texto: str, modelos: list[str], buscar: bool = False, temperatura: float = 0.3
    ) -> tuple[str, list[str]]:
        """Devuelve (respuesta, fuentes)."""
        cuerpo: dict = {
            "contents": [{"role": "user", "parts": [{"text": texto}]}],
            "generationConfig": {"temperature": temperatura},
        }
        if buscar:
            cuerpo["tools"] = [{"google_search": {}}]
        motivos: list[str] = []
        for modelo in modelos:
            if modelo in self.no_existen or (modelo, buscar) in self.agotados:
                motivos.append(f"{modelo}: sin cupo o dado de baja")
                continue
            for intento in range(3):
                try:
                    r = await self._post(modelo, cuerpo, buscar)
                except requests.RequestException as e:
                    motivos.append(f"{modelo}: {type(e).__name__}")
                    await asyncio.sleep(min(PAUSA, 5) * (intento + 1))
                    continue
                if r is None:
                    motivos.append(f"{modelo}: sin cupo o dado de baja")
                    break
                if r.status_code == 200:
                    respuesta, fuentes = self._leer(r.json())
                    if respuesta:
                        return respuesta, fuentes
                    motivos.append(f"{modelo}: respuesta vacía")
                    continue
                motivos.append(f"{modelo}: HTTP {r.status_code}")
                if r.status_code == 404:
                    break
                if r.status_code == 429:
                    if (modelo, buscar) in self.agotados:
                        break
                    await asyncio.sleep(self._demora(r))
                    continue
                if r.status_code >= 500:
                    await asyncio.sleep(min(PAUSA, 5) * (intento + 1))
                    continue
                break  # 400/403: reintentar no ayuda
        raise SinCupo("; ".join(motivos) or "no hay modelos configurados")

    @staticmethod
    def _demora(r: requests.Response) -> float:
        m = re.search(r'"retryDelay":\s*"([\d.]+)s"', r.text)
        return float(m.group(1)) + 1 if m else 30.0

    @staticmethod
    def _leer(datos: dict) -> tuple[str, list[str]]:
        c = (datos.get("candidates") or [{}])[0]
        partes = (c.get("content") or {}).get("parts") or []
        texto = "".join(p.get("text", "") for p in partes if not p.get("thought")).strip()
        trozos = (c.get("groundingMetadata") or {}).get("groundingChunks") or []
        fuentes = [f"{t['web'].get('title', 'source')}: {t['web']['uri']}" for t in trozos if t.get("web", {}).get("uri")]
        return texto, fuentes


gemini = Gemini()

# Cada pronóstico de una misma pregunta parte de una mirada distinta; después se toma la mediana.
MIRADAS = [
    "Start from the outside view: find the closest reference class, state its base rate, and only then adjust for specifics.",
    "Start from the inside view: read the resolution criteria literally, list what must happen before the deadline and how long each step usually takes.",
    "Start as a skeptic: write the strongest case against your first impression and check whether recent news is noise before you settle.",
]


class LlmGemini(GeneralLlm):
    """Se comporta como los modelos de la plantilla, pero usa el cliente de arriba."""

    def __init__(self, modelos: list[str], miradas: bool = False, temperatura: float = 0.3) -> None:
        super().__init__(model=f"gemini/{modelos[0]}", temperature=temperatura)
        self.modelos = modelos
        self.temperatura = temperatura
        self._miradas = itertools.cycle(MIRADAS) if miradas else None

    async def invoke(self, prompt, system_prompt: str | None = None) -> str:  # type: ignore[override]
        texto = prompt if isinstance(prompt, str) else str(prompt)
        antes = [t for t in (system_prompt, next(self._miradas) if self._miradas else None) if t]
        respuesta, _ = await gemini.pedir("\n\n".join([*antes, texto]), self.modelos, temperatura=self.temperatura)
        return respuesta
