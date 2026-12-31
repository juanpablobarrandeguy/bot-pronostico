"""Pruebas sin internet: un Gemini de mentira contesta en la propia máquina.
    uv run python -m unittest discover tests"""
import asyncio, json, os, sys, threading, unittest
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

VISTOS: list[dict] = []
PLAN: dict[str, list[int]] = {}  # modelo -> códigos HTTP a devolver antes de responder bien


class Falso(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def responder(self, codigo, cuerpo):
        d = json.dumps(cuerpo).encode()
        self.send_response(codigo); self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)

    def do_GET(self):
        self.responder(200, {"models": [{"name": "models/bueno", "supportedGenerationMethods": ["generateContent"]}]})

    def do_POST(self):
        cuerpo = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        modelo = self.path.split("/models/")[1].split(":")[0]
        texto, buscar = cuerpo["contents"][0]["parts"][0]["text"], "tools" in cuerpo
        VISTOS.append({"modelo": modelo, "texto": texto, "buscar": buscar, "clave": self.headers.get("x-goog-api-key"), "url": self.path})
        if PLAN.get(modelo):
            c = PLAN[modelo].pop(0)
            return self.responder(c, {"error": {"code": c, "message": "PerDay" if c == 429 else "x"}})
        if buscar: r = "Status: unchanged since December."
        elif "json" in texto.lower() and "Percentile 10: 10" in texto:
            r = json.dumps([{"percentile": p, "value": v} for p, v in ((.1, 10), (.2, 20), (.4, 40), (.6, 60), (.8, 80), (.9, 90))])
        elif "json" in texto.lower() and "Red: 70" in texto:
            r = json.dumps({"predicted_options": [{"option_name": "Red", "probability": .7}, {"option_name": "Blue", "probability": .3}]})
        elif "Percentile 10" in texto: r = "Why.\nPercentile 10: 10\nPercentile 20: 20\nPercentile 40: 40\nPercentile 60: 60\nPercentile 80: 80\nPercentile 90: 90"
        elif "The options are" in texto: r = "Why.\nRed: 70%\nBlue: 30%"
        else: r = "First guess Probability: 50%. After review.\nProbability: " + ("20" if "outside view" in texto else "30" if "inside view" in texto else "90") + "%"
        self.responder(200, {"candidates": [{"content": {"parts": [{"text": "x", "thought": True}, {"text": r}]},
            "groundingMetadata": {"groundingChunks": [{"web": {"title": "Reuters", "uri": "https://example.com/a"}}]} if buscar else {}}]})


srv = HTTPServer(("127.0.0.1", 0), Falso)
threading.Thread(target=srv.serve_forever, daemon=True).start()
os.environ.update(GEMINI_BASE_URL=f"http://127.0.0.1:{srv.server_port}", GEMINI_API_KEY="clave-falsa", METACULUS_TOKEN="falso",
                  GEMINI_PAUSA_SEGUNDOS="0.01", GEMINI_MODELOS="viejo,bueno", GEMINI_MODELOS_BUSQUEDA="bueno", NO_PROXY="127.0.0.1", no_proxy="127.0.0.1")
sys.path.insert(0, str(Path(__file__).parent.parent))
import mi_bot  # noqa: E402
from gemini import gemini  # noqa: E402
from forecasting_tools import BinaryQuestion, ForecastReport, MultipleChoiceQuestion, NumericQuestion  # noqa: E402

COMUN = dict(question_text="Will X happen?", background_info="b", resolution_criteria="r", fine_print="f", page_url="https://www.metaculus.com/questions/1", id_of_post=1, id_of_question=1)


class Pruebas(unittest.TestCase):
    def setUp(self):
        VISTOS.clear(); PLAN.clear(); gemini.no_existen.clear(); gemini.agotados.clear(); gemini._traba = asyncio.Lock()

    def correr(self, q):
        r = asyncio.run(mi_bot.crear_bot(publicar=False).forecast_questions([q], return_exceptions=True))[0]
        if isinstance(r, BaseException): raise r
        return r

    def test_probabilidad(self):
        f = mi_bot.leer_probabilidad
        self.assertEqual(f("Probability: 50% ... **Probability:** 12.5%"), 0.125)
        self.assertEqual((f("Probability: 0%"), f("Probability: 100%"), f("nada"), f("Probability: 400%")), (0.01, 0.99, None, None))

    def test_binaria_mediana_y_modelo_dado_de_baja(self):
        PLAN["viejo"] = [404]
        r = self.correr(BinaryQuestion(**COMUN))
        self.assertIsInstance(r, ForecastReport)
        self.assertAlmostEqual(r.prediction, 0.30)  # mediana de 20, 30 y 90
        self.assertEqual(sum(v["modelo"] == "viejo" for v in VISTOS), 1)
        self.assertIn("https://example.com/a", r.explanation)
        self.assertEqual(sum(v["buscar"] for v in VISTOS), 1)
        self.assertTrue(all(v["clave"] == "clave-falsa" and "clave" not in v["url"] for v in VISTOS))

    def test_numerica(self):
        r = self.correr(NumericQuestion(**COMUN, upper_bound=100, lower_bound=0, open_upper_bound=False, open_lower_bound=False, unit_of_measure="u"))
        self.assertGreater(len(r.prediction.declared_percentiles), 5)

    def test_opciones(self):
        r = self.correr(MultipleChoiceQuestion(**COMUN, options=["Red", "Blue"]))
        self.assertAlmostEqual({o.option_name: o.probability for o in r.prediction.predicted_options}["Red"], 0.7, places=2)

    def test_sin_busqueda_igual_pronostica(self):
        PLAN["bueno"] = [429]  # se agota la búsqueda, no el modelo
        r = self.correr(BinaryQuestion(**COMUN))
        self.assertIn("No live search", r.explanation)

    def test_sin_cupo_falla_y_no_inventa(self):
        PLAN["viejo"], PLAN["bueno"] = [404], [429, 429]
        with self.assertRaises(Exception):
            self.correr(BinaryQuestion(**COMUN))

    def test_ensayo_completo(self):
        q = BinaryQuestion(**COMUN)
        orig, mi_bot.buscar_preguntas = mi_bot.buscar_preguntas, lambda *a, **k: [q]
        try: self.assertEqual(mi_bot.correr("ensayo"), 0)
        finally: mi_bot.buscar_preguntas = orig

    def test_orden_y_tope(self):
        ya = datetime.now(timezone.utc)
        qs = [BinaryQuestion(**{**COMUN, "id_of_question": i}, close_time=ya + timedelta(hours=h), already_forecasted=a) for i, h, a in ((1, 9, False), (2, 1, False), (3, 0.5, True), (4, 5, False))]
        class C:
            def get_all_open_questions_from_tournament(self, t): return qs
        orig, mi_bot.MetaculusClient = mi_bot.MetaculusClient, C
        try: self.assertEqual([q.id_of_question for q in mi_bot.buscar_preguntas(["t"], 2, False)], [2, 4])
        finally: mi_bot.MetaculusClient = orig


if __name__ == "__main__":
    unittest.main()
