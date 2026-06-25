"""
ai_core.py — Asistente personal generico "Z"
Logica compartida de IA y gestion de perfil.
Todo se construye dinamicamente desde profile.json.
Sin datos personales hardcodeados — funciona para cualquier persona.
"""

import json
import os
import re
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from groq import Groq
import google.generativeai as genai

# ============================================================
#  CONFIG
# ============================================================
MODEL = "llama-3.1-8b-instant"
GEMINI_MODEL = "gemini-2.0-flash"
PROFILE_PATH = Path(__file__).parent / "profile.json"
CHAT_ID_PATH = Path(__file__).parent / ".chat_id"

logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO)
logger = logging.getLogger(__name__)

# Cooldown: si ambos proveedores fallan, no reintentar por N segundos
_last_fail_time = 0
COOLDOWN_SECONDS = 300  # 5 minutos

# Ventana de silencio: NO enviar reminders entre estas horas
SILENCIO_INICIO = 22   # 10 PM
SILENCIO_FIN = 6       # 6 AM

DIAS = ["Lunes", "Martes", "Miercoles", "Jueves", "Viernes", "Sabado", "Domingo"]
MESES = ["", "enero", "febrero", "marzo", "abril", "mayo", "junio",
         "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"]

# ============================================================
#  CIUDADES UTC — para extraer zona horaria del onboarding
# ============================================================
CIUDADES_UTC = {
    "bogota": -5, "colombia": -5, "medellin": -5, "cali": -5,
    "barranquilla": -5, "cartagena": -5,
    "mexico": -6, "cdmx": -6, "monterrey": -6, "guadalajara": -6,
    "buenos aires": -3, "argentina": -3, "cordoba": -3, "rosario": -3,
    "santiago": -4, "chile": -4, "valparaiso": -4,
    "lima": -5, "peru": -5, "cusco": -5,
    "quito": -5, "ecuador": -5,
    "caracas": -4, "venezuela": -4,
    "la paz": -4, "bolivia": -4,
    "montevideo": -3, "uruguay": -3,
    "asuncion": -4, "paraguay": -4,
    "madrid": 1, "españa": 1, "espana": 1, "barcelona": 1, "valencia": 1,
    "sevilla": 1, "malaga": 1, "bilbao": 1,
    "london": 0, "uk": 0, "londres": 0, "manchester": 0,
    "paris": 1, "francia": 1, "lyon": 1,
    "berlin": 1, "alemania": 1, "munich": 1,
    "roma": 1, "italia": 1, "milan": 1,
    "amsterdam": 1, "holanda": 1, "netherlands": 1,
    "lisboa": 0, "portugal": 0, "oporto": 0,
    "new york": -5, "ny": -5, "manhattan": -5,
    "los angeles": -8, "la": -8, "california": -8,
    "chicago": -6, "illinois": -6,
    "miami": -5, "florida": -5,
    "san francisco": -8, "sf": -8,
    "seattle": -8, "washington": -5,
    "boston": -5, "philadelphia": -5,
    "denver": -7, "houston": -6, "dallas": -6, "atlanta": -5,
    "toronto": -5, "canada": -5, "vancouver": -8, "montreal": -5,
    "tokyo": 9, "japan": 9, "japon": 9, "osaka": 9,
    "sydney": 10, "australia": 10, "melbourne": 10,
    "singapore": 8, "singapur": 8,
    "hong kong": 8, "hongkong": 8,
    "seoul": 9, "corea": 9, "korea": 9,
    "bangkok": 7, "thailand": 7, "tailandia": 7,
    "dubai": 4, "riyadh": 3, "arabia": 3,
    "mumbai": 5.5, "india": 5.5, "delhi": 5.5,
    "moscow": 3, "rusia": 3,
    "istanbul": 3, "turquia": 3,
    "cairo": 2, "egipto": 2,
    "johannesburg": 2, "sudafrica": 2,
    "nairobi": 3, "kenia": 3,
    "auckland": 12, "nueva zelanda": 12,
    "honolulu": -10, "hawaii": -10,
    "anchorage": -9, "alaska": -9,
}

# ============================================================
#  DEFAULT PROFILE (sin datos personales, sin suposiciones)
# ============================================================
DEFAULT_PROFILE = {
    "nombre": "",
    "zona_horario_offset": -5,
    "onboarding_completado": False,
    "descripcion": "",
    "horario": {"normal": [], "especial": None},
    "rastreadores": [],
    "hitos": [],
    "config": {},
    "dinamico": {
        "rastreo_semanal": {},
        "rastreo_mensual": {},
        "gastos_semana": [],
        "gastos_mes": [],
        "pendientes": [],
        "notas": [],
        "contexto_hoy": [],
        "contexto_hoy_fecha": "",
        "conversacion_hoy": [],
        "conversacion_hoy_fecha": "",
        "registro_diario": [],
        "semana_inicio": "",
        "mes_inicio": "",
        "estado_animo": None,
        "hitos_completados": [],
    },
    "conversation_history": [],
}


# ============================================================
#  PROFILE — carga / guardado / chat_id
# ============================================================
def _normalizar_pendientes(pendientes: list) -> list:
    """Asegura que todos los pendientes sean dicts {tarea, fecha}."""
    resultado = []
    for p in pendientes:
        if isinstance(p, dict) and "tarea" in p:
            resultado.append(p)
        elif isinstance(p, str) and p.strip():
            resultado.append({"tarea": p.strip(), "fecha": today_str()})
    return resultado


def _tarea_text(p) -> str:
    """Extrae el texto de una tarea, sea dict o string."""
    if isinstance(p, dict):
        return p.get("tarea", "(sin texto)")
    return str(p)


def load_profile() -> dict:
    """Carga el perfil desde JSON. Si no existe, crea el default."""
    try:
        profile = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
        # Normalizar pendientes que sean strings en vez de dicts
        din = profile.get("dinamico", {})
        if din.get("pendientes"):
            din["pendientes"] = _normalizar_pendientes(din["pendientes"])
        return profile
    except (FileNotFoundError, json.JSONDecodeError):
        save_profile(DEFAULT_PROFILE)
        return json.loads(json.dumps(DEFAULT_PROFILE))


def save_profile(profile: dict) -> None:
    """Guarda el perfil a JSON."""
    PROFILE_PATH.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")


def get_chat_id() -> int | None:
    """Retorna el chat_id guardado (o None si no existe)."""
    try:
        return int(CHAT_ID_PATH.read_text().strip())
    except (FileNotFoundError, ValueError):
        return None


def set_chat_id(cid: int) -> None:
    """Guarda el chat_id."""
    CHAT_ID_PATH.write_text(str(cid))


# ============================================================
#  ZONA HORARIA (dinamica desde perfil)
# ============================================================
def _get_tz_offset() -> int:
    """Retorna el offset UTC configurado en el perfil."""
    try:
        return int(load_profile().get("zona_horario_offset", -5))
    except (TypeError, ValueError):
        return -5


def _get_tz() -> timezone:
    """Retorna la zona horaria configurada en el perfil."""
    return timezone(timedelta(hours=_get_tz_offset()))


def now_local() -> datetime:
    """Retorna la hora actual en la zona horaria del perfil."""
    return datetime.now(_get_tz())


def en_silencio() -> bool:
    """Retorna True si la hora actual esta en ventana de silencio (10PM-6AM)."""
    h = now_local().hour
    if SILENCIO_INICIO > SILENCIO_FIN:
        return h >= SILENCIO_INICIO or h < SILENCIO_FIN
    else:
        return SILENCIO_FIN <= h < SILENCIO_INICIO


def today_str() -> str:
    """Fecha actual en formato YYYY-MM-DD (zona local)."""
    return now_local().strftime("%Y-%m-%d")


def tomorrow_str() -> str:
    """Manana en formato YYYY-MM-DD (zona local)."""
    return (now_local() + timedelta(days=1)).strftime("%Y-%m-%d")


def month_str() -> str:
    """Mes actual en formato YYYY-MM (zona local)."""
    return now_local().strftime("%Y-%m")


# ============================================================
#  DIA / INFO
# ============================================================
def day_info() -> dict:
    """Retorna informacion del dia actual."""
    now = now_local()
    dia = DIAS[now.weekday()]
    return {
        "fecha": f"{dia} {now.day} de {MESES[now.month]} de {now.year}",
        "fecha_corta": f"{now.day} {MESES[now.month][:3]}",
        "dia": dia,
        "hora_actual": now.strftime("%H:%M"),
        "hora_24": now.hour,
        "es_lunes": now.weekday() == 0,
        "es_viernes": now.weekday() == 4,
        "es_fin_de_semana": now.weekday() >= 5,
        "fecha_str": now.strftime("%Y-%m-%d"),
        "mes_str": now.strftime("%Y-%m"),
    }


# ============================================================
#  GEMINI + GROQ — Doble proveedor con fallback
# ============================================================
_groq_client = None
_gemini_model = None


def get_groq() -> Groq:
    """Inicializa y retorna cliente Groq (lazy init)."""
    global _groq_client
    if _groq_client is None:
        api_key = os.environ.get("GROQ_API_KEY", "")
        if not api_key:
            raise ValueError("GROQ_API_KEY no configurada en el entorno")
        logger.info("Groq: cliente inicializado")
        _groq_client = Groq(api_key=api_key)
    return _groq_client


def get_gemini():
    """Inicializa y retorna modelo Gemini (lazy init)."""
    global _gemini_model
    if _gemini_model is None:
        api_key = os.environ.get("GEMINI_API_KEY", "")
        if not api_key:
            raise ValueError("GEMINI_API_KEY no configurada en el entorno")
        genai.configure(api_key=api_key)
        _gemini_model = genai.GenerativeModel(GEMINI_MODEL)
        logger.info("Gemini: modelo '%s' inicializado", GEMINI_MODEL)
    return _gemini_model


def _ask_llm(messages: list, temperature: float = 0.7,
             max_tokens: int = 800, task_name: str = "chat") -> str:
    """
    Pregunta a la IA con fallback: Gemini primero, Groq como respaldo.
    Si ambos fallan, lanza RuntimeError con detalle del error por proveedor.
    Incluye cooldown de 5 minutos tras fallo de ambos.
    """
    global _last_fail_time

    # Cooldown check
    now = time.time()
    elapsed = now - _last_fail_time
    if _last_fail_time > 0 and elapsed < COOLDOWN_SECONDS:
        remaining = int(COOLDOWN_SECONDS - elapsed)
        raise RuntimeError(
            f"⏳ IA en cooldown ({remaining}s restantes). "
            f"Espera o usa comandos que no necesitan IA."
        )

    # Separar system prompt de los mensajes de chat
    system_parts = []
    chat_messages = []
    for msg in messages:
        if msg.get("role") == "system":
            system_parts.append(msg.get("content", ""))
        else:
            chat_messages.append(msg)
    system_text = "\n".join(system_parts).strip()

    errors = []

    # ── Intento 1: Gemini ─────────────────────────────────
    try:
        model = get_gemini()
        contents = []
        if system_text:
            contents.append({"role": "user", "parts": [f"[INSTRUCCIONES DEL SISTEMA]\n{system_text}"]})
            contents.append({"role": "model", "parts": ["Entendido. Aplicare estas instrucciones."]})

        for msg in chat_messages:
            role = "model" if msg.get("role") == "assistant" else "user"
            contents.append({"role": role, "parts": [msg.get("content", "")]})

        response = model.generate_content(
            contents=contents,
            generation_config={
                "temperature": temperature,
                "max_output_tokens": max_tokens,
            },
        )

        reply = response.text.strip()
        if reply:
            logger.info("LLM OK via GEMINI/%s (tarea: %s)", GEMINI_MODEL, task_name)
            return reply
        errors.append(("Gemini", "respuesta vacia del modelo"))

    except ImportError:
        errors.append(("Gemini", "paquete google.generativeai no instalado"))
    except ValueError as e:
        errors.append(("Gemini", f"API key no configurada: {e}"))
    except Exception as e:
        err_str = str(e)
        errors.append(("Gemini", err_str))
        logger.warning("GEMINI fallo (tarea: %s): %s", task_name, err_str[:200])

    # ── Intento 2: Groq ───────────────────────────────────
    try:
        resp = get_groq().chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        reply = resp.choices[0].message.content.strip()
        if reply:
            logger.info("LLM OK via GROQ/%s (tarea: %s)", MODEL, task_name)
            return reply
        errors.append(("Groq", "respuesta vacia del modelo"))

    except Exception as e:
        err_str = str(e)
        errors.append(("Groq", err_str))
        logger.error("GROQ fallo (tarea: %s): %s", task_name, err_str[:200])

    # ── Ambos fallaron ────────────────────────────────────
    _last_fail_time = time.time()

    detail_lines = []
    for prov, err in errors:
        err_short = err[:120]
        if "rate_limit" in err.lower() or "429" in err:
            detail_lines.append(f"  • {prov}: LIMITE DE USO (rate limit 429)")
        elif "api_key" in err.lower() or "not configurada" in err.lower():
            detail_lines.append(f"  • {prov}: API KEY no configurada")
        elif "quota" in err.lower():
            detail_lines.append(f"  • {prov}: CUOTA agotada")
        else:
            detail_lines.append(f"  • {prov}: {err_short}")

    error_msg = (
        f"⏳ Todos los proveedores de IA fallaron (tarea: {task_name}):\n"
        + "\n".join(detail_lines)
        + "\n\nEspera unos minutos e intenta de nuevo."
    )
    raise RuntimeError(error_msg)


# ============================================================
#  HORARIO — slots desde profile.json
# ============================================================
def get_slots_hoy() -> list:
    """Retorna los slots del dia de hoy (especial o normal)."""
    profile = load_profile()
    horario = profile.get("horario", {})
    # Si hay horario especial para hoy
    especial = horario.get("especial")
    if especial and isinstance(especial, dict):
        for fecha_key, slots in especial.items():
            if fecha_key == today_str():
                return slots
    return horario.get("normal", [])


def get_horario_hoy() -> str:
    """Vista formateada del horario de hoy con marcadores de actual/proximo."""
    slots = get_slots_hoy()
    d = day_info()
    now = now_local()
    hora_actual = now.hour * 60 + now.minute

    header = f"🗓 Cronograma — {d['fecha']}\n"
    header += "─" * 28 + "\n"

    if not slots:
        return header + "  (Sin horario configurado)"

    lines = [header]
    slot_actual = None
    proximo = None

    for i, s in enumerate(slots):
        hora_str = s.get("hora", "00:00")
        try:
            h, m = map(int, hora_str.split(":"))
        except (ValueError, AttributeError):
            h, m = 0, 0
        slot_min = h * 60 + m
        siguiente_min = None
        if i + 1 < len(slots):
            sig_str = slots[i + 1].get("hora", "00:00")
            try:
                sh, sm = map(int, sig_str.split(":"))
                siguiente_min = sh * 60 + sm
            except (ValueError, AttributeError):
                pass

        activo = slot_min <= hora_actual and (siguiente_min is None or hora_actual < siguiente_min)
        pasado = siguiente_min is not None and hora_actual >= siguiente_min

        marker = ""
        if activo:
            marker = " ◀ ACTUAL"
            slot_actual = s
        elif pasado:
            marker = " ✓"
        elif slot_actual is None and slot_min > hora_actual:
            if proximo is None:
                marker = " → PROXIMO"
                proximo = s

        icono = s.get("icono", "📌")
        actividad = s.get("actividad", "?")
        lines.append(f"  {icono} {hora_str}  {actividad}{marker}")

    if slot_actual:
        lines.append(f"\n🎯 Ahora: {slot_actual.get('actividad', '?')}")
    if proximo:
        lines.append(f"⏭ Proximo: {proximo.get('actividad', '?')} a las {proximo.get('hora', '?')}")

    return "\n".join(lines)


# ============================================================
#  HITOS — desde profile.json
# ============================================================
def get_proximos_hitos(dias: int = 30) -> list:
    """Retorna hitos en los proximos N dias, ordenados por fecha."""
    hoy = now_local().date()
    profile = load_profile()
    completados = set(profile.get("dinamico", {}).get("hitos_completados", []))
    hitos = profile.get("hitos", [])

    proximos = []
    for hito in hitos:
        if hito["id"] in completados:
            continue
        try:
            partes = hito["fecha"].split("-")
            fecha_hito = datetime(int(partes[0]), int(partes[1]), int(partes[2])).date()
            delta = (fecha_hito - hoy).days
            if 0 <= delta <= dias:
                proximos.append({**hito, "dias_restantes": delta})
        except (ValueError, IndexError):
            pass

    return sorted(proximos, key=lambda x: x["dias_restantes"])


def get_hitos() -> str:
    """Vista rapida de todos los hitos."""
    hoy = now_local().date()
    profile = load_profile()
    hitos = profile.get("hitos", [])
    completados = set(profile.get("dinamico", {}).get("hitos_completados", []))

    if not hitos:
        return "🎯 Sin hitos configurados."

    lineas = ["🎯 Hitos", "─" * 30]
    vencidos = 0

    for hito in hitos:
        done = "✅" if hito["id"] in completados else ""
        critico = "🔴" if hito.get("critico") else "🟡"
        try:
            partes = hito["fecha"].split("-")
            fecha_hito = datetime(int(partes[0]), int(partes[1]), int(partes[2])).date()
            delta = (fecha_hito - hoy).days
            if delta < 0:
                if hito["id"] not in completados:
                    lineas.append(f"  {critico} {done} VENCIDO: {hito['texto']} ({hito['fecha']})")
                    vencidos += 1
                continue
            if delta == 0:
                dias_txt = "HOY"
            elif delta == 1:
                dias_txt = "MANANA"
            else:
                dias_txt = f"{delta} dias"
            lineas.append(f"  {critico} {done} {dias_txt}: {hito['texto']}")
        except (ValueError, IndexError):
            lineas.append(f"  {critico} {done} {hito['texto']} ({hito['fecha']})")

    if vencidos:
        lineas.append(f"\n⚠ {vencidos} hito(s) VENCIDO(S) sin completar!")
    return "\n".join(lineas)


def completar_hito(hito_id: str) -> str:
    """Marca un hito como completado."""
    profile = load_profile()
    din = profile.get("dinamico", {})
    hitos = profile.get("hitos", [])
    completados = din.get("hitos_completados", [])

    ids_validos = {h["id"] for h in hitos}
    if hito_id not in ids_validos:
        return f"❌ Hito '{hito_id}' no existe. Usa /hitos para ver la lista."

    if hito_id in completados:
        return f"✅ '{hito_id}' ya estaba completado."

    completados.append(hito_id)
    din["hitos_completados"] = completados
    profile["dinamico"] = din
    save_profile(profile)

    texto = next((h["texto"] for h in hitos if h["id"] == hito_id), hito_id)
    return f"✅ Hito completado: {texto}"


# ============================================================
#  RASTREO — trackers genericos
# ============================================================
def registrar_valor(tracker_id: str, valor: float) -> str:
    """Registra un valor en un tracker (acumulativo suma, estado reemplaza)."""
    profile = load_profile()
    rastreadores = profile.get("rastreadores", [])

    tracker = next((t for t in rastreadores if t["id"] == tracker_id), None)
    if not tracker:
        return f"❌ Tracker '{tracker_id}' no existe."

    nombre = tracker["nombre"]
    unidad = tracker.get("unidad", "")
    tipo = tracker.get("tipo", "acumulativo")
    meta = tracker.get("meta_semanal")

    din = profile.get("dinamico", {})
    rastreo_sem = din.get("rastreo_semanal", {})
    rastreo_mes = din.get("rastreo_mensual", {})

    if tipo == "acumulativo":
        rastreo_sem[tracker_id] = rastreo_sem.get(tracker_id, 0) + valor
        rastreo_mes[tracker_id] = rastreo_mes.get(tracker_id, 0) + valor
    else:
        rastreo_sem[tracker_id] = valor
        rastreo_mes[tracker_id] = valor

    din["rastreo_semanal"] = rastreo_sem
    din["rastreo_mensual"] = rastreo_mes
    profile["dinamico"] = din
    save_profile(profile)

    val_sem = rastreo_sem[tracker_id]
    unidad_txt = f" {unidad}" if unidad else ""

    if meta:
        restante = max(0, meta - val_sem)
        pct = min(100, int(val_sem / meta * 100)) if meta > 0 else 0
        return f"📊 {nombre}: +{valor}{unidad_txt} → {val_sem}{unidad_txt} sem ({pct}% meta, faltan {restante:.1f})"

    return f"📊 {nombre}: +{valor}{unidad_txt} → {val_sem}{unidad_txt} sem"


def agregar_gasto(monto: int, concepto: str) -> str:
    """Agrega un gasto a la lista semanal y mensual."""
    profile = load_profile()
    hoy = today_str()
    gasto = {"concepto": concepto, "monto": monto, "fecha": hoy}
    din = profile.get("dinamico", {})
    gastos_semana = din.get("gastos_semana", []) + [gasto]
    gastos_mes = din.get("gastos_mes", []) + [gasto]

    # Mantener ultimos 50 gastos
    din["gastos_semana"] = gastos_semana[-50:]
    din["gastos_mes"] = gastos_mes[-50:]
    profile["dinamico"] = din
    save_profile(profile)
    return f"💸 {monto:,} — {concepto}"


def get_finanzas() -> str:
    """Resumen de trackers + gastos."""
    profile = load_profile()
    din = profile.get("dinamico", {})
    rastreadores = profile.get("rastreadores", [])
    rastreo_sem = din.get("rastreo_semanal", {})
    rastreo_mes = din.get("rastreo_mensual", {})

    gasto_sem = sum(g.get("monto", 0) for g in din.get("gastos_semana", []))
    gasto_mes = sum(g.get("monto", 0) for g in din.get("gastos_mes", []))

    lineas = ["💰 Resumen", "─" * 28]

    if rastreadores:
        for t in rastreadores:
            tid = t["id"]
            nombre = t["nombre"]
            unidad = t.get("unidad", "")
            meta = t.get("meta_semanal")
            v_sem = rastreo_sem.get(tid, 0)
            v_mes = rastreo_mes.get(tid, 0)
            unidad_txt = f" {unidad}" if unidad else ""

            if meta:
                pct = min(100, int(v_sem / meta * 100)) if meta > 0 else 0
                lineas.append(f"  {nombre}: {v_sem}{unidad_txt} sem ({pct}%) | {v_mes}{unidad_txt} mes")
            else:
                lineas.append(f"  {nombre}: {v_sem}{unidad_txt} sem | {v_mes}{unidad_txt} mes")
    else:
        lineas.append("  (Sin trackers)")

    lineas.append(f"\n  💸 Gastos: {gasto_sem:,} sem | {gasto_mes:,} mes")

    # Detalle de gastos sem
    gastos_list = din.get("gastos_semana", [])
    if gastos_list:
        lineas.append("\n  Gastos esta semana:")
        for g in gastos_list[-10:]:
            lineas.append(f"    • {g.get('monto', 0):,} — {g.get('concepto', '?')}")

    return "\n".join(lineas)


def get_analisis_mensual() -> str:
    """Analisis mensual generado por LLM."""
    profile = load_profile()
    nombre = profile.get("nombre", "usuario")
    din = profile.get("dinamico", {})
    rastreadores = profile.get("rastreadores", [])
    rastreo_mes = din.get("rastreo_mensual", {})
    config = profile.get("config", {})

    gasto_mes = sum(g.get("monto", 0) for g in din.get("gastos_mes", []))
    notas = din.get("notas", [])
    registro = din.get("registro_diario", [])

    # Construir datos de trackers
    trackers_txt = ""
    for t in rastreadores:
        tid = t["id"]
        trackers_txt += f"- {t['nombre']}: {rastreo_mes.get(tid, 0)} {t.get('unidad', '')}\n"

    prompt = f"""Analiza el mes de {nombre} y da un veredicto honesto en max 10 lineas.

Datos del mes:
- Gastos totales: {gasto_mes:,}
- Rastreo:
{trackers_txt if trackers_txt else "(sin trackers)"}
- Config/contexto: {json.dumps(config, ensure_ascii=False)}
- Notas: {json.dumps(notas[-10:], ensure_ascii=False)}
- Registro diario (ultimos dias):
{json.dumps(registro[-14:], ensure_ascii=False)}

Da: veredicto (aprobado/reprobado), 1 cosa buena, 1 cosa a mejorar, 1 accion concreta.
Espanol casual, directo."""

    try:
        return _ask_llm(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=300,
            task_name="analisis_mensual",
        )
    except Exception as e:
        logger.error("Error en analisis mensual: %s", e)
        return f"No pude generar el analisis ({type(e).__name__}). Intenta luego."


# ============================================================
#  TAREAS / PENDIENTES
# ============================================================
def agregar_pendiente(tarea: str) -> str:
    """Agrega un pendiente."""
    profile = load_profile()
    hoy = today_str()
    din = profile.get("dinamico", {})
    pendientes = din.get("pendientes", []) + [{"tarea": tarea, "fecha": hoy}]
    din["pendientes"] = pendientes
    profile["dinamico"] = din
    save_profile(profile)
    return f"📌 Agregado: {tarea}"


def completar_pendiente(idx: int) -> str:
    """Completa un pendiente por numero (1-based)."""
    profile = load_profile()
    din = profile.get("dinamico", {})
    pendientes = din.get("pendientes", [])

    if idx < 1 or idx > len(pendientes):
        return f"Numero invalido. Hay {len(pendientes)} pendientes (1-{len(pendientes) if pendientes else 0})"

    completada = pendientes.pop(idx - 1)
    din["pendientes"] = pendientes
    profile["dinamico"] = din
    save_profile(profile)
    return f"✅ Completado: {_tarea_text(completada)}"


def get_pendientes() -> str:
    """Vista de pendientes."""
    profile = load_profile()
    pendientes = profile.get("dinamico", {}).get("pendientes", [])
    if not pendientes:
        return "📋 No hay pendientes."
    lines = [f"📋 Pendientes ({len(pendientes)})"]
    for i, p in enumerate(pendientes, 1):
        texto = _tarea_text(p)
        fecha = p.get("fecha", "?") if isinstance(p, dict) else "?"
        lines.append(f"  {i}. {texto} (para {fecha})")
    return "\n".join(lines)


# ============================================================
#  CHECKS DIARIOS / SEMANALES / MENSUALES
# ============================================================
def _archivar_dia_anterior(profile: dict, fecha_anterior: str) -> None:
    """Genera un resumen del dia anterior y lo guarda en registro_diario."""
    nombre = profile.get("nombre", "usuario")
    din = profile.get("dinamico", {})
    contexto = din.get("contexto_hoy", [])
    conversaciones = din.get("conversacion_hoy", [])

    if not contexto and not conversaciones:
        resumen = "Sin interaccion con el bot."
    else:
        ctx_txt = "\n".join(f"- {c}" for c in contexto) if contexto else "(sin planes mencionados)"
        conv_txt = "\n".join(f"  {nombre}: {c}" for c in conversaciones[-10:]) if conversaciones else "(sin conversaciones)"

        prompt = f"""Resume en MAXIMO 2 LINEAS lo que paso en el dia de {nombre}.
Fecha: {fecha_anterior}

Planes que menciono:
{ctx_txt}

Conversaciones que tuvo (ultimos mensajes):
{conv_txt}

Incluye lo mas relevante del dia.
Espanol, conciso, sin emoji. Solo datos."""

        try:
            resumen = _ask_llm(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=150,
                task_name="resumen_diario",
            )
        except Exception as e:
            logger.warning("Error generando resumen diario: %s", e)
            resumen = "Error generando resumen."

    # Agregar al registro (mantener ultimos 30 dias)
    registro = din.get("registro_diario", [])
    registro.append({"fecha": fecha_anterior, "resumen": resumen})
    din["registro_diario"] = registro[-30:]


def check_daily_context(profile: dict) -> dict:
    """Resetea contexto_hoy si cambio el dia. Archiva el dia anterior."""
    din = profile.get("dinamico", {})
    hoy = today_str()
    fecha_ctx = din.get("contexto_hoy_fecha", "")
    fecha_conv = din.get("conversacion_hoy_fecha", "")

    if fecha_ctx != hoy:
        if fecha_ctx and fecha_ctx != hoy:
            try:
                _archivar_dia_anterior(profile, fecha_ctx)
            except Exception as e:
                logger.warning("Error archivando dia anterior: %s", e)
        din["contexto_hoy"] = []
        din["contexto_hoy_fecha"] = hoy

    if fecha_conv != hoy:
        din["conversacion_hoy"] = []
        din["conversacion_hoy_fecha"] = hoy

    profile["dinamico"] = din
    save_profile(profile)
    return profile


def check_weekly_reset(profile: dict) -> dict:
    """Resetea contadores semanales cada lunes automaticamente."""
    din = profile.get("dinamico", {})
    hoy = today_str()
    semana_inicio = din.get("semana_inicio", "")
    now = now_local()

    if now.weekday() == 0 and semana_inicio != hoy:
        logger.info("Reset semanal automatico")
        din["rastreo_semanal"] = {}
        din["gastos_semana"] = []
        din["semana_inicio"] = hoy
        profile["dinamico"] = din
        save_profile(profile)
    return profile


def check_monthly_reset(profile: dict) -> dict:
    """Resetea contadores mensuales cada 1ro automaticamente."""
    din = profile.get("dinamico", {})
    hoy = today_str()
    mes_inicio = din.get("mes_inicio", "")
    now = now_local()

    if now.day == 1 and mes_inicio != hoy:
        logger.info("Reset mensual automatico")
        din["rastreo_mensual"] = {}
        din["gastos_mes"] = []
        din["mes_inicio"] = hoy
        profile["dinamico"] = din
        save_profile(profile)
    return profile


# ============================================================
#  SYSTEM PROMPT — 100% dinamico desde profile.json
# ============================================================
def build_system_prompt(profile: dict) -> str:
    """Construye el system prompt usando solo datos del perfil."""
    profile = check_daily_context(profile)
    profile = check_weekly_reset(profile)
    profile = check_monthly_reset(profile)

    nombre = profile.get("nombre", "usuario")
    descripcion = profile.get("descripcion", "")
    config = profile.get("config", {})
    rastreadores = profile.get("rastreadores", [])
    din = profile.get("dinamico", {})
    d = day_info()

    # ── Secciones dinamicas ──────────────────────────

    # Contexto personal (de config)
    contexto_seccion = ""
    if config:
        lineas = []
        for clave, valor in config.items():
            if valor:
                lineas.append(f"- {clave}: {valor}")
        if lineas:
            contexto_seccion = "## CONTEXTO\n" + "\n".join(lineas)

    # Descripcion
    desc_seccion = ""
    if descripcion:
        desc_seccion = f"{descripcion}"

    # Horario de hoy
    horario_seccion = ""
    slots = get_slots_hoy()
    if slots:
        slot_lines = []
        for s in slots:
            icono = s.get("icono", "📌")
            hora = s.get("hora", "?")
            actividad = s.get("actividad", "?")
            slot_lines.append(f"  {icono} {hora}  {actividad}")
        horario_seccion = "## CRONOGRAMA\n" + "\n".join(slot_lines)

    # Rastreo activo
    rastreo_seccion = ""
    rastreo_sem = din.get("rastreo_semanal", {})
    rastreo_mes = din.get("rastreo_mensual", {})
    if rastreadores:
        rastreo_lines = []
        for t in rastreadores:
            tid = t["id"]
            nombre_t = t["nombre"]
            unidad = t.get("unidad", "")
            meta = t.get("meta_semanal")
            v_sem = rastreo_sem.get(tid, 0)
            v_mes = rastreo_mes.get(tid, 0)
            tipo = t.get("tipo", "acumulativo")
            unidad_txt = f" {unidad}" if unidad else ""

            if meta:
                pct = min(100, int(v_sem / meta * 100)) if meta > 0 else 0
                rastreo_lines.append(
                    f"  - {nombre_t}: {v_sem}{unidad_txt} sem ({pct}% de meta {meta}) "
                    f"| {v_mes}{unidad_txt} mes [{tipo}]"
                )
            else:
                rastreo_lines.append(
                    f"  - {nombre_t}: {v_sem}{unidad_txt} sem | {v_mes}{unidad_txt} mes [{tipo}]"
                )
        if rastreo_lines:
            rastreo_seccion = "## RASTREO ACTIVO\n" + "\n".join(rastreo_lines)

    # Gastos
    gasto_sem = sum(g.get("monto", 0) for g in din.get("gastos_semana", []))
    gasto_mes = sum(g.get("monto", 0) for g in din.get("gastos_mes", []))
    gastos_seccion = ""
    if din.get("gastos_semana") or din.get("gastos_mes"):
        gastos_seccion = f"## GASTOS\n- Semana: {gasto_sem:,}\n- Mes: {gasto_mes:,}"

    # Hitos proximos
    hitos_seccion = ""
    proximos = get_proximos_hitos(30)
    if proximos:
        hito_lines = []
        for h in proximos:
            urgencia = "URGENTE" if h.get("critico") and h["dias_restantes"] <= 7 else (
                "IMPORTANTE" if h.get("critico") else "info"
            )
            hito_lines.append(f"  - [{urgencia}] {h['texto']} ({h['dias_restantes']} dias)")
        hitos_seccion = "## HITOS PROXIMOS (30 dias)\n" + "\n".join(hito_lines)

    # Registro diario ultimos 7 dias
    diario_seccion = ""
    registro = din.get("registro_diario", [])
    if registro:
        ultimos = registro[-7:]

        def _fmt_fecha(fecha_str):
            try:
                partes = fecha_str.split("-")
                dia_num = int(partes[2])
                mes_idx = int(partes[1])
                return f"{dia_num} {MESES[mes_idx][:3]}"
            except (IndexError, ValueError):
                return fecha_str

        lineas_diario = []
        for entry in ultimos:
            fmt = _fmt_fecha(entry["fecha"])
            lineas_diario.append(f"  - {fmt}: {entry['resumen']}")
        diario_seccion = (
            "\n## ULTIMOS DIAS\n"
            + "\n".join(lineas_diario)
            + f"\nSi {nombre} pregunta como le fue, usa estos datos. No adivines."
        )

    # Contexto de hoy
    contexto_hoy_txt = ""
    contexto_hoy = din.get("contexto_hoy", [])
    if contexto_hoy:
        ctx_lines = "\n".join(f"  - {c}" for c in contexto_hoy)
        contexto_hoy_txt = f"\n## PLANES DE HOY\n{ctx_lines}\nSi le preguntas sobre el dia o le sugieres algo, ten esto en cuenta."

    # Pendientes
    pendientes_txt = ""
    pendientes = din.get("pendientes", [])
    if pendientes:
        items = "\n".join(f"  {i+1}. {_tarea_text(p)}" for i, p in enumerate(pendientes))
        pendientes_txt = f"\n## PENDIENTES\n{items}"

    # Estado de animo
    animo_txt = ""
    animo = din.get("estado_animo")
    if animo:
        animo_txt = f"\n- Estado de animo: {animo}"

    # Notas recientes
    notas_txt = ""
    notas = din.get("notas", [])[-3:]
    if notas:
        notas_txt = "\n## NOTAS RECIENTES\n" + "\n".join(f"  - {n}" for n in notas)

    return f"""Eres "Z", el asistente personal de {nombre}.
Eres como un amigo inteligente que lo conoce bien — directo, casual, util.
{desc_seccion}

{contexto_seccion}

{horario_seccion}

{rastreo_seccion}

{gastos_seccion}

{hitos_seccion}

{diario_seccion}

{contexto_hoy_txt}

{pendientes_txt}

{notas_txt}

{animo_txt}

## HOY: {d['fecha']} — {d['hora_actual']}

## REGLAS
1. ESPANOL, tono casual, mensajes CORTOS (max 5-6 lineas)
2. NUNCA sermonear ni tono de coach
3. Si pregunta algo general → respondelo bien + conecta con su contexto si aplica
4. Si detectas dato nuevo → confirmale que lo guardaste
5. Se honesto con los numeros
6. Si menciona cambiar su horario → genera JSON nuevo de slots
7. Si menciona algo que pueda rastrearse con sus trackers → confirmale que lo guardaste"""


# ============================================================
#  RECORDATORIO POR SLOT
# ============================================================
def generate_reminder(slot_id: str) -> str:
    """Genera un recordatorio para un slot del cronograma."""
    profile = load_profile()
    nombre = profile.get("nombre", "usuario")

    if en_silencio():
        logger.info("Reminder SKIP (ventana de silencio): %s", slot_id)
        return "SKIP"

    slots = get_slots_hoy()
    slot = next((s for s in slots if s["id"] == slot_id), None)
    if not slot:
        return "SKIP"

    slot_tipo = slot.get("tipo", "")

    # ── Slots de salud: texto fijo (sin IA) ──────────
    if slot_tipo == "salud":
        actividad = slot.get("actividad", "").lower()
        icono = slot.get("icono", "💊")
        if "agua" in actividad or "hidrata" in actividad:
            return f"{icono} Toma agua ahora."
        elif "diente" in actividad or "cepill" in actividad:
            return f"{icono} Cepillate los dientes."
        elif "estir" in actividad or "stretch" in actividad:
            return f"{icono} Levantate y estirate 2 minutos."
        elif "descans" in actividad or "break" in actividad:
            return f"{icono} Descansa la vista. Mira algo lejos 20 segundos."
        elif "supl" in actividad or "vitamina" in actividad:
            return f"{icono} Toma tus suplementos."
        elif "frut" in actividad or "snack" in actividad:
            return f"{icono} Come una fruta o snack sano."
        elif "sueño" in actividad or "dormir" in actividad or "noche" in actividad:
            return f"{icono} Hora de preparar tu rutina de noche."
        elif "medit" in actividad:
            return f"{icono} 5 minutos de respiracion profunda."
        else:
            return f"{icono} {slot.get('actividad', 'Salud')}"

    # ── Slots flex/check: SKIP si no hay contexto ─────
    if slot_tipo in ("flex", "check"):
        profile = check_daily_context(profile)
        contexto = profile.get("dinamico", {}).get("contexto_hoy", [])
        if not contexto:
            return "SKIP"

    # ── Otros slots: usan IA ──────────────────────────
    profile = check_daily_context(profile)
    profile = check_weekly_reset(profile)
    profile = check_monthly_reset(profile)
    din = profile.get("dinamico", {})
    contexto = din.get("contexto_hoy", [])
    d = day_info()
    pendientes = din.get("pendientes", [])

    contexto_txt = "\n".join(f"  - {c}" for c in contexto) if contexto else "(nada especial)"
    pendientes_txt = f"Pendientes: {len(pendientes)}" if pendientes else ""

    contexto_block = f"""## CONTEXTO DEL DIA
Hora: {slot['hora']} | Dia: {d['fecha']}
{pendientes_txt}

LO QUE {nombre.upper()} DIJO HOY:
{contexto_txt}"""

    if slot_tipo == "flex":
        prompt = f"""Son las {slot['hora']}. Revisa el contexto del dia de {nombre}.

{contexto_block}

Basado en esto, hay algo util que valga la pena decirle RIGHT NOW?
Considera: cambio de planes? algo urgente? deadline?
Si hay algo util, di 1-2 lineas max. Empieza con {slot.get('icono', '🔔')}
Si NO hay nada que valga la pena mencionar, responde EXACTAMENTE: SKIP
Espanol casual. No inventes cosas ni repitas lo obvio."""
    elif slot_tipo == "check":
        prompt = f"""Son las {slot['hora']}. Revisa el contexto del dia de {nombre}.

{contexto_block}

Basado en esto, hay algo importante que decirle?
Si hay algo util, di 1-2 lineas max. Empieza con {slot.get('icono', '🔔')}
Si no, responde EXACTAMENTE: SKIP
Espanol casual."""
    elif slot_tipo == "inicio":
        prompt = f"""Genera un mensaje de inicio de dia para {nombre}.

{contexto_block}
Actividad: {slot['actividad']}

Reglas:
- Empieza con {slot.get('icono', '☀️')}
- Max 4 lineas, directo
- Mencionale el plan del dia (su cronograma) si es relevante
- Espanol casual, sin sermon"""
    elif slot_tipo == "fin":
        prompt = f"""Genera un mensaje de cierre de dia para {nombre}.

{contexto_block}
Actividad: {slot['actividad']}

Reglas:
- Empieza con {slot.get('icono', '🌙')}
- Max 4 lineas, directo
- Resumen rapido del dia si hay contexto
- Espanol casual"""
    else:  # productivo, plan, o cualquier otro
        prompt = f"""Recordatorio para {nombre}.

{contexto_block}
Actividad: {slot['actividad']}

Reglas:
- Empieza con {slot.get('icono', '📌')}
- Max 2 lineas, directo
- Si {nombre} dijo algo hoy que afecta esta actividad, adaptate
- Espanol casual"""

    try:
        result = _ask_llm(
            messages=[
                {"role": "system", "content": build_system_prompt(profile)},
                {"role": "user", "content": prompt},
            ],
            temperature=0.8,
            max_tokens=120,
            task_name="reminder",
        )
        if result.upper().strip() == "SKIP":
            return "SKIP"
        return result
    except Exception as e:
        logger.error("Error generando reminder: %s", e)
        if slot_tipo in ("flex", "check"):
            return "SKIP"
        return f"{slot.get('icono', '📌')} {slot.get('actividad', '?')}"


# ============================================================
#  EXTRACCION DE ACTUALIZACIONES DEL PERFIL
# ============================================================
def extract_profile_update(user_message: str, profile: dict) -> dict | None:
    """
    Usa LLM para detectar si el usuario menciono algo que deba
    rastrearse/actualizarse. Retorna dict con datos o None.
    """
    if profile is None:
        profile = load_profile()
    nombre = profile.get("nombre", "usuario")
    din = profile.get("dinamico", {})
    rastreadores = profile.get("rastreadores", [])
    hoy = today_str()
    manana = tomorrow_str()

    # Construir descripciones de trackers para el prompt
    trackers_desc = ""
    for t in rastreadores:
        trackers_desc += (
            f"  - id: {t['id']}, nombre: {t['nombre']}, "
            f"unidad: {t.get('unidad', '')}, tipo: {t.get('tipo', 'acumulativo')}\n"
        )

    try:
        text = _ask_llm(
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"Eres un extractor de datos silencioso para {nombre}. "
                        "Del mensaje del usuario, determina si hay informacion nueva "
                        "que deba guardarse en su perfil.\n\n"
                        f"Hoy: {hoy} | Manana: {manana}\n\n"
                        f"Trackers activos:\n{trackers_desc if trackers_desc else '(ninguno)'}\n\n"
                        f"Rastreo semanal actual: {json.dumps(din.get('rastreo_semanal', {}))}\n"
                        f"Rastreo mensual actual: {json.dumps(din.get('rastreo_mensual', {}))}\n"
                        f"Pendientes: {json.dumps(din.get('pendientes', []), ensure_ascii=False)}\n\n"
                        "Campos posibles a extraer:\n"
                        "- rastreo_update: dict con {tracker_id: valor} si menciono un valor para alguno de sus trackers. "
                        "Si dice algo como 'hice 3 horas' y tiene un tracker de horas con id 'horas_trabajo' → "
                        '{rastreo_update: {"horas_trabajo": 3}}\n'
                        "- gastos: lista de dicts con 'concepto' y 'monto' si menciono un gasto\n"
                        "- pendientes: lista de strings si menciono cosas que debe hacer\n"
                        "- notas: lista de strings si dijo algo IMPORTANTE sobre su vida, metas, decisiones\n"
                        "- contexto_hoy: lista de strings si dijo algo sobre SUS PLANES DE HOY\n"
                        "- estado_animo: string corta si expreso claramente como se siente\n"
                        "- horario_nuevo: lista de slots si pidio cambiar su horario (cada slot: {id, hora, actividad, icono, tipo})\n"
                        "- hitos: lista de dicts {id, fecha, texto, critico} si menciono fechas/eventos importantes\n\n"
                        "REGLAS:\n"
                        "- Solo extrae si hay datos NUEVOS concretos\n"
                        "- NO extraigas si solo pregunta o conversa\n"
                        "- Para rastreo_update: detecta frases como 'hice X horas', 'gaste Y', 'corrí Z km'\n"
                        "- Para gastos: detecta 'gaste', 'compre', 'pague', 'pagué' con monto\n"
                        "- Para pendientes: detecta 'tengo que', 'debo', 'necesito hacer'\n"
                        "- Para hitos: detecta fechas importantes con eventos ('el 15 de julio es mi examen')\n\n"
                        'Si no hay update: {"update":false}\n'
                        'Si hay update: {"update":true,"data":{"campo":"valor"}}\n'
                        "Importante: para rastreo_update el valor es NUMERICO."
                    ),
                },
                {"role": "user", "content": user_message},
            ],
            temperature=0.0,
            max_tokens=500,
            task_name="extract_profile",
        )
        text = re.sub(r"^```json?\s*", "", text.strip())
        text = re.sub(r"\s*```$", "", text)
        result = json.loads(text)

        if result.get("update") and result.get("data"):
            return result["data"]
    except Exception as e:
        logger.warning("Error extrayendo update de perfil: %s", e)
    return None


def apply_update(data: dict, profile: dict | None = None) -> None:
    """Aplica una actualizacion extraida al perfil."""
    if profile is None:
        profile = load_profile()
    din = profile.get("dinamico", {})

    for key, value in data.items():
        if key == "rastreo_update" and isinstance(value, dict):
            # Aplicar a rastreo semanal y mensual
            rastreo_sem = din.get("rastreo_semanal", {})
            rastreo_mes = din.get("rastreo_mensual", {})
            rastreadores = profile.get("rastreadores", [])
            tracker_map = {t["id"]: t for t in rastreadores}

            for tid, val in value.items():
                if not isinstance(val, (int, float)):
                    try:
                        val = float(val)
                    except (ValueError, TypeError):
                        continue
                tracker = tracker_map.get(tid, {})
                tipo = tracker.get("tipo", "acumulativo")
                if tipo == "acumulativo":
                    rastreo_sem[tid] = rastreo_sem.get(tid, 0) + val
                    rastreo_mes[tid] = rastreo_mes.get(tid, 0) + val
                else:
                    rastreo_sem[tid] = val
                    rastreo_mes[tid] = val

            din["rastreo_semanal"] = rastreo_sem
            din["rastreo_mensual"] = rastreo_mes

        elif key == "gastos" and isinstance(value, list):
            hoy = today_str()
            gastos_semana = din.get("gastos_semana", [])
            gastos_mes = din.get("gastos_mes", [])
            for g in value:
                if isinstance(g, dict) and g.get("monto") is not None:
                    gasto = {"concepto": g.get("concepto", "?"), "monto": g["monto"], "fecha": hoy}
                    gastos_semana.append(gasto)
                    gastos_mes.append(gasto)
            din["gastos_semana"] = gastos_semana[-50:]
            din["gastos_mes"] = gastos_mes[-50:]

        elif key == "pendientes" and isinstance(value, list):
            hoy = today_str()
            pendientes = din.get("pendientes", [])
            for p in value:
                if isinstance(p, str):
                    pendientes.append({"tarea": p, "fecha": hoy})
                elif isinstance(p, dict) and p.get("tarea"):
                    pendientes.append({"tarea": p["tarea"], "fecha": hoy})
            din["pendientes"] = pendientes

        elif key == "notas" and isinstance(value, list):
            existentes = din.get("notas", [])
            for n in value:
                if isinstance(n, str) and n not in existentes:
                    existentes.append(n)
            din["notas"] = existentes[-50:]

        elif key == "contexto_hoy" and isinstance(value, list):
            existente = din.get("contexto_hoy", [])
            for c in value:
                if isinstance(c, str) and c not in existente:
                    existente.append(c)
            din["contexto_hoy"] = existente

        elif key == "estado_animo" and isinstance(value, str):
            din["estado_animo"] = value

        elif key == "horario_nuevo" and isinstance(value, list):
            # Validar estructura basica de slots
            slots_validos = []
            for s in value:
                if isinstance(s, dict) and s.get("id") and s.get("hora"):
                    slots_validos.append(s)
            if slots_validos:
                profile["horario"]["normal"] = slots_validos

        elif key == "hitos" and isinstance(value, list):
            hitos = profile.get("hitos", [])
            ids_existentes = {h["id"] for h in hitos}
            for h in value:
                if isinstance(h, dict) and h.get("id") and h.get("fecha"):
                    if h["id"] not in ids_existentes:
                        hitos.append(h)
                        ids_existentes.add(h["id"])
            profile["hitos"] = hitos

    profile["dinamico"] = din
    save_profile(profile)


# ============================================================
#  ONBOARDING
# ============================================================
def _extraer_offset_zonahoraria(texto: str) -> int | None:
    """Extrae offset UTC de un texto usando CIUDADES_UTC o numero directo."""
    texto_lower = texto.lower().strip()

    # Buscar numero directo (ej: "UTC-5", "UTC+3", "-5", "+9")
    # Patron: UTC[+-]N o standalone [+-]N
    match = re.search(r'utc\s*([+-]?\d+(?:\.\d+)?)', texto_lower)
    if not match:
        match = re.search(r'(?:zona\s*horaria|offset|gmt|utc)\s*[=:]\s*([+-]?\d+(?:\.\d+)?)', texto_lower)
    if not match:
        # Buscar numero standalone como "-5" o "+3" (con signo)
        match = re.search(r'(?:^|\s)([+-]\d+(?:\.\d+)?)\s*(?:\s|$)', texto_lower)

    if match:
        try:
            return float(match.group(1))
        except ValueError:
            pass

    # Buscar ciudad en CIUDADES_UTC
    # Ordenar por largo de clave para priorizar matches mas especificos
    ciudades_sorted = sorted(CIUDADES_UTC.keys(), key=len, reverse=True)
    for ciudad in ciudades_sorted:
        if ciudad in texto_lower:
            return CIUDADES_UTC[ciudad]

    return None


def procesar_onboarding(user_message: str) -> str:
    """Procesa la conversacion de onboarding. Retorna la respuesta."""
    profile = load_profile()
    din = profile.get("dinamico", {})
    estado = din.get("onboarding_estado", "nombre")

    try:
        if estado == "nombre":
            # Guardar nombre
            nombre = user_message.strip()
            # Limpiar si incluye saludo o algo extra
            nombre = re.sub(r'^[Hh]ola[,.\s]*', '', nombre)
            nombre = re.sub(r'^[Mm]e llamo\s+', '', nombre)
            nombre = re.sub(r'^[Ss]oy\s+', '', nombre)
            nombre = nombre.strip().split()[0] if nombre else ""

            if not nombre:
                return "¿Como te llamas? Dime tu nombre."

            profile["nombre"] = nombre
            din["onboarding_estado"] = "zona_horaria"
            profile["dinamico"] = din
            save_profile(profile)
            return f"¡Hola {nombre}! ¿En que ciudad/pais estás? (para ajustar tu zona horaria)"

        elif estado == "zona_horaria":
            # Extraer offset
            offset = _extraer_offset_zonahoraria(user_message)

            if offset is None:
                # Intentar con LLM como fallback
                try:
                    prompt = (
                        f"Del siguiente mensaje, extrae SOLO la ciudad o pais mencionado. "
                        f"Responde SOLO con el nombre de la ciudad/pais, sin explicaciones.\n"
                        f"Mensaje: '{user_message}'"
                    )
                    lugar = _ask_llm(
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.0, max_tokens=30, task_name="extraer_lugar",
                    ).strip()
                    offset = _extraer_offset_zonahoraria(lugar)
                except Exception:
                    pass

            if offset is not None:
                profile["zona_horario_offset"] = int(offset) if offset == int(offset) else offset
                din["onboarding_estado"] = "vida_diaria"
                profile["dinamico"] = din
                save_profile(profile)
                offset_display = f"{offset:+.0f}" if offset == int(offset) else str(offset)
                return (
                    f"Zona horaria: UTC{offset_display}. "
                    "Ahora cuentame brevemente tu dia tipico. "
                    "¿A que hora te despiertas, que haces, a que hora duermes? "
                    "(trabajo, estudio, ejercicio, etc.)"
                )
            else:
                return "No pude identificar tu zona horaria. ¿Puedes decirme tu UTC? (ej: -5, +3, 0)"

        elif estado == "vida_diaria":
            # Usar LLM para extraer horario y descripcion
            try:
                prompt = f"""Analiza el dia tipico de {profile.get('nombre', 'usuario')} y extrae:

1. Una descripcion breve (2-3 frases) de su vida/rutina.
2. Una lista de slots de horario en formato JSON.
3. Cualquier otra info relevante (trabajo, estudios, intereses, metas).

Responde SOLO en JSON con esta estructura:
{{
  "descripcion": "breve descripcion de su vida",
  "slots": [
    {{"id": "wake", "hora": "7:00", "actividad": "Despertar", "icono": "☀️", "tipo": "inicio"}},
    {{"id": "work", "hora": "9:00", "actividad": "Trabajo", "icono": "💼", "tipo": "productivo"}},
    {{"id": "sleep", "hora": "23:00", "actividad": "Dormir", "icono": "🌙", "tipo": "fin"}}
  ],
  "config": {{
    "trabajo": "",
    "ciudad": "",
    "meta_principal": ""
  }}
}}

Tipos validos: inicio, fin, productivo, salud, flex, check, plan
Cada slot debe tener: id (sin espacios), hora (HH:MM), actividad, icono (emoji), tipo.
Genera 4-8 slots que capturen los momentos mas importantes del dia.
El JSON debe ser VALIDO."""

                respuesta = _ask_llm(
                    messages=[{"role": "user", "content": f"Mi dia tipico:\n{user_message}"}],
                    temperature=0.3,
                    max_tokens=500,
                    task_name="onboarding_horario",
                )

                # Limpiar y parsear JSON
                texto = re.sub(r"^```json?\s*", "", respuesta.strip())
                texto = re.sub(r"\s*```$", "", texto)
                # Intentar encontrar el JSON dentro de la respuesta
                match = re.search(r'\{[\s\S]*\}', texto)
                if match:
                    data = json.loads(match.group())

                    # Guardar descripcion
                    if data.get("descripcion"):
                        profile["descripcion"] = data["descripcion"]

                    # Guardar slots
                    if data.get("slots") and isinstance(data["slots"], list):
                        slots_validos = []
                        for s in data["slots"]:
                            if isinstance(s, dict) and s.get("id") and s.get("hora"):
                                slots_validos.append(s)
                        if slots_validos:
                            profile["horario"]["normal"] = slots_validos

                    # Guardar config
                    if data.get("config") and isinstance(data["config"], dict):
                        existing_config = profile.get("config", {})
                        for k, v in data["config"].items():
                            if v:
                                existing_config[k] = v
                        profile["config"] = existing_config

                    din["onboarding_estado"] = "rastreo"
                    profile["dinamico"] = din
                    save_profile(profile)

                    horario_preview = ""
                    if slots_validos:
                        slot_lines = [f"  {s.get('icono','📌')} {s.get('hora','')}  {s.get('actividad','')}" for s in slots_validos]
                        horario_preview = "\n\nTu horario:\n" + "\n".join(slot_lines)

                    return f"Perfecto, ya tengo tu rutina.{horario_preview}\n\n¿Hay algo que quieras rastrear? Ejemplos: horas de trabajo, gastos, ejercicio, estudio. Si no necesitas rastrear nada, dime 'nada'."

            except (json.JSONDecodeError, KeyError) as e:
                logger.warning("Error parseando onboarding vida_diaria: %s", e)
                return "No pude interpretar tu rutina. ¿Puedes ser mas breve? Dime las actividades principales del dia y a que hora."
            except Exception as e:
                logger.error("Error en onboarding vida_diaria: %s", e)
                return f"Error procesando tu informacion. Intenta de nuevo. ({type(e).__name__})"

        elif estado == "rastreo":
            texto_lower = user_message.lower().strip()

            # Si no quiere rastrear nada
            if any(p in texto_lower for p in ["nada", "no", "ninguno", "nada por ahora", "saltar", "no necesito"]):
                din["onboarding_estado"] = "listo"
                profile["dinamico"] = din
                save_profile(profile)
                return _generar_bienvenida(profile)

            # Usar LLM para extraer trackers
            try:
                prompt = """Del siguiente mensaje, extrae las cosas que el usuario quiere rastrear.
Responde SOLO en JSON:
{{
  "rastreadores": [
    {{
      "id": "horas_trabajo",
      "nombre": "Horas de trabajo",
      "unidad": "horas",
      "tipo": "acumulativo",
      "meta_semanal": 40
    }}
  ]
}}

Tipos validos: "acumulativo" (suma) o "estado" (ultimo valor)
El id debe ser sin espacios, en minusculas, snake_case.
meta_semanal es opcional (solo si menciona una meta).
El JSON debe ser VALIDO. Si no menciona nada que rastrear, devuelve: {{"rastreadores": []}}"""

                respuesta = _ask_llm(
                    messages=[{"role": "user", "content": user_message}],
                    temperature=0.0,
                    max_tokens=300,
                    task_name="onboarding_rastreo",
                )

                texto = re.sub(r"^```json?\s*", "", respuesta.strip())
                texto = re.sub(r"\s*```$", "", texto)
                match = re.search(r'\{[\s\S]*\}', texto)
                if match:
                    data = json.loads(match.group())
                    rastreadores = data.get("rastreadores", [])

                    if rastreadores:
                        # Validar y guardar
                        validos = []
                        for t in rastreadores:
                            if isinstance(t, dict) and t.get("id") and t.get("nombre"):
                                if "tipo" not in t:
                                    t["tipo"] = "acumulativo"
                                if "unidad" not in t:
                                    t["unidad"] = ""
                                validos.append(t)
                        profile["rastreadores"] = validos

                    # Avanzar a listo
                    din["onboarding_estado"] = "listo"
                    profile["dinamico"] = din
                    save_profile(profile)
                    return _generar_bienvenida(profile)

            except (json.JSONDecodeError, KeyError) as e:
                logger.warning("Error parseando onboarding rastreo: %s", e)
                return "No pude interpretar que quieres rastrear. Dime 'nada' para saltar, o ejemplo: 'quiero rastrear horas de trabajo y gastos'."
            except Exception as e:
                logger.error("Error en onboarding rastreo: %s", e)
                return f"Error. Intenta de nuevo o dime 'nada' para saltar. ({type(e).__name__})"

        elif estado == "listo":
            return _generar_bienvenida(profile)

        else:
            # Estado desconocido, reiniciar onboarding
            din["onboarding_estado"] = "nombre"
            profile["dinamico"] = din
            save_profile(profile)
            return procesar_onboarding(user_message)

    except Exception as e:
        logger.error("Error inesperado en onboarding: %s", e)
        return "Error en el proceso. Intenta de nuevo."


def _generar_bienvenida(profile: dict) -> str:
    """Genera mensaje de bienvenida al terminar el onboarding."""
    nombre = profile.get("nombre", "amigo")

    # Marcar onboarding como completado
    profile["onboarding_completado"] = True
    din = profile.get("dinamico", {})
    if "onboarding_estado" in din:
        del din["onboarding_estado"]
    profile["dinamico"] = din
    save_profile(profile)

    # Construir resumen
    slots = profile.get("horario", {}).get("normal", [])
    rastreadores = profile.get("rastreadores", [])
    hitos = profile.get("hitos", [])
    config = profile.get("config", {})

    msg = f"¡Listo {nombre}! 🎉 Ya soy tu asistente.\n\n"

    if slots:
        msg += "🗓 Tu horario:\n"
        for s in slots:
            msg += f"  {s.get('icono','📌')} {s.get('hora','')}  {s.get('actividad','')}\n"
        msg += "\n"

    if rastreadores:
        msg += "📊 Lo que rastrearemos:\n"
        for t in rastreadores:
            meta = f" (meta: {t.get('meta_semanal')} {t.get('unidad','')}/sem)" if t.get("meta_semanal") else ""
            msg += f"  • {t['nombre']}{meta}\n"
        msg += "\n"

    if hitos:
        msg += "🎯 Hitos pendientes:\n"
        for h in hitos:
            msg += f"  • {h['texto']} ({h['fecha']})\n"
        msg += "\n"

    if config:
        msg += "📋 Lo que sé de ti:\n"
        for k, v in config.items():
            if v:
                msg += f"  • {k}: {v}\n"
        msg += "\n"

    msg += (
        "Puedes:\n"
        "• /horario — ver tu cronograma\n"
        "• /finanzas — resumen de rastreo\n"
        "• /pendientes — ver/completar tareas\n"
        "• /hitos — ver fechas importantes\n"
        "• /ayuda — ver todos los comandos\n\n"
        "O simplemente hablame como un amigo. 💬"
    )
    return msg


# ============================================================
#  CHAT CONVERSACIONAL
# ============================================================
def chat(user_message: str, is_morning: bool = False) -> str:
    """Funcion principal de chat. Enruta onboarding si aplica."""
    profile = load_profile()

    # Si no completó onboarding, ir a onboarding
    if not profile.get("onboarding_completado", False):
        return procesar_onboarding(user_message)

    profile = check_daily_context(profile)
    profile = check_weekly_reset(profile)
    profile = check_monthly_reset(profile)
    history = profile.get("conversation_history", [])
    d = day_info()
    nombre = profile.get("nombre", "usuario")

    # Detectar si pide cambiar horario
    horario_keywords = ["horario", "cambia", "mueve", "agrega", "borra", "elimina",
                        "slot", "cronograma", "resetea", "quita", "pon", "modifica"]
    pide_horario = any(kw in user_message.lower() for kw in horario_keywords)

    if pide_horario:
        slots_actual = get_slots_hoy()
        slots_info = json.dumps(slots_actual, ensure_ascii=False, indent=2)
        user_msg_enhanced = f"{user_message}\n\n[Slots actuales del dia]:\n{slots_info}"
    else:
        user_msg_enhanced = user_message

    if is_morning:
        pendientes = profile.get("dinamico", {}).get("pendientes", [])
        pend_txt = json.dumps(pendientes, ensure_ascii=False) if pendientes else "(ninguno)"
        user_msg_enhanced = (
            f"Planifica el dia de hoy para {nombre}.\n"
            f"Dia: {d['fecha']}\n"
            f"Pendientes: {pend_txt}\n"
            f"Dale un plan concreto en max 8 lineas."
        )

    # Armar mensajes
    system_prompt = build_system_prompt(profile)
    messages = [{"role": "system", "content": system_prompt}]

    # Historial (ultimos 20 mensajes)
    for msg in history[-20:]:
        messages.append(msg)

    # Si pide cambiar horario, dar instrucciones al modelo
    if pide_horario:
        messages.append({
            "role": "system",
            "content": (
                "El usuario quiere modificar su horario. Haz lo siguiente:\n"
                "1. Modifica los slots como pidio\n"
                "2. Devuelve tu respuesta normal explicando el cambio\n"
                "3. Al final, en una linea separada que empiece con HORARIO_UPDATE:, "
                "pon el JSON de la lista de slots:\n"
                '   HORARIO_UPDATE:[{"id","hora","actividad","icono","tipo"},...]\n'
                "Cada slot debe tener: id, hora, actividad, icono, tipo\n"
                "IMPORTANTE: El JSON debe ser VALIDO.\n"
                "Si el usuario pide resetear, devuelve: HORARIO_UPDATE:null"
            )
        })

    messages.append({"role": "user", "content": user_msg_enhanced})

    try:
        reply = _ask_llm(
            messages=messages,
            temperature=0.7,
            max_tokens=2000 if pide_horario else 800,
            task_name="chat",
        )

        # Extraer actualizacion de horario si viene en la respuesta
        if pide_horario and "HORARIO_UPDATE:" in reply:
            parts = reply.split("HORARIO_UPDATE:")
            reply_clean = parts[0].strip()
            try:
                raw = parts[1].strip()
                raw = re.sub(r',\s*([\]}])', r'\1', raw)
                horario_data = json.loads(raw)

                if horario_data is None:
                    profile["horario"]["normal"] = []
                    reply_clean += "\n\n✅ Horario reseteado."
                elif isinstance(horario_data, list):
                    slots_validos = []
                    for s in horario_data:
                        if isinstance(s, dict) and s.get("id") and s.get("hora"):
                            slots_validos.append(s)
                    if slots_validos:
                        profile["horario"]["normal"] = slots_validos
                        reply_clean += f"\n\n✅ Horario guardado ({len(slots_validos)} slots)."
                    else:
                        reply_clean += "\n\n⚠ No se encontraron slots validos."
                else:
                    reply_clean += "\n\n⚠ Formato de horario no reconocido."

                save_profile(profile)
            except (json.JSONDecodeError, ValueError) as e:
                logger.warning("Horario JSON parse error: %s", e)
                reply_clean += "\n\n⚠ Error guardando el horario. Intenta de nuevo."
            reply = reply_clean

        # Actualizar historial
        history.append({"role": "user", "content": user_message})
        history.append({"role": "assistant", "content": reply})
        if len(history) > 40:
            history = history[-40:]
        profile["conversation_history"] = history

        # Acumular en conversacion_hoy (para registro diario)
        din = profile.get("dinamico", {})
        conv_hoy = din.get("conversacion_hoy", [])
        conv_hoy.append(user_message)
        din["conversacion_hoy"] = conv_hoy[-30:]
        din["conversacion_hoy_fecha"] = today_str()
        profile["dinamico"] = din

        # Extraer actualizaciones silenciosas del perfil
        if not pide_horario:
            update = extract_profile_update(user_message, profile)
            if update:
                apply_update(update, profile)

        save_profile(profile)
        return reply

    except RuntimeError as e:
        logger.error("Error en chat: %s", e)
        return str(e)
    except Exception as e:
        logger.error("Error inesperado en chat: %s", e)
        return f"Error inesperado: {e}. Intenta de nuevo."


# ============================================================
#  CRON JOBS (para programar recordatorios)
# ============================================================
def get_cron_jobs(secret: str) -> list:
    """Genera la lista de URLs para cron-job.org desde los slots del horario."""
    base_url = os.environ.get("PA_URL", "https://TU_USUARIO.pythonanywhere.com")
    jobs = []

    slots = load_profile().get("horario", {}).get("normal", [])
    tz_offset = _get_tz_offset()

    for slot in slots:
        hora_str = slot.get("hora", "00:00")
        try:
            h, m = map(int, hora_str.split(":"))
        except (ValueError, AttributeError):
            continue

        utc_h = h - tz_offset
        utc_day_offset = ""
        if utc_h >= 24:
            utc_h -= 24
            utc_day_offset = " (next day)"
        elif utc_h < 0:
            utc_h += 24
            utc_day_offset = " (prev day)"

        jobs.append({
            "icono": slot.get("icono", "📌"),
            "descripcion": slot.get("actividad", "?"),
            "hora_local": hora_str,
            "hora_utc": f"{utc_h:02d}:{m:02d}{utc_day_offset}",
            "url": f"{base_url}/remind/{secret}/{slot['id']}",
        })

    # Job extra: resumen semanal domingo 21:00 local
    summary_h = 21
    summary_utc_h = summary_h - tz_offset
    summary_day_offset = ""
    if summary_utc_h >= 24:
        summary_utc_h -= 24
        summary_day_offset = " (next day)"
    elif summary_utc_h < 0:
        summary_utc_h += 24
        summary_day_offset = " (prev day)"

    jobs.append({
        "icono": "📊",
        "descripcion": "Resumen semanal (domingo noche)",
        "hora_local": f"{summary_h}:00 (domingo)",
        "hora_utc": f"{summary_utc_h:02d}:00 (lunes){summary_day_offset}",
        "url": f"{base_url}/remind/{secret}/weekly_summary",
    })

    return jobs


# ============================================================
#  RESUMEN SEMANAL
# ============================================================
def get_resumen_semanal() -> str:
    """Resumen semanal con datos de rastreo y registro diario."""
    profile = load_profile()
    din = profile.get("dinamico", {})
    nombre = profile.get("nombre", "usuario")
    rastreadores = profile.get("rastreadores", [])
    rastreo_sem = din.get("rastreo_semanal", {})
    rastreo_mes = din.get("rastreo_mensual", {})

    gasto_sem = sum(g.get("monto", 0) for g in din.get("gastos_semana", []))
    gasto_mes = sum(g.get("monto", 0) for g in din.get("gastos_mes", []))
    pendientes = din.get("pendientes", [])
    notas = din.get("notas", [])

    # Dias de la semana del registro diario
    registro = din.get("registro_diario", [])
    now = now_local()
    weekday = now.weekday()
    inicio_semana = now - timedelta(days=weekday)
    dias_semana = []
    for entry in registro:
        try:
            partes = entry["fecha"].split("-")
            fecha_entry = datetime(int(partes[0]), int(partes[1]), int(partes[2])).replace(tzinfo=_get_tz())
            if fecha_entry.date() >= inicio_semana.date() and fecha_entry.date() <= now.date():
                dias_semana.append(entry)
        except (ValueError, IndexError):
            pass

    dias_txt = ""
    if dias_semana:
        dias_lines = []
        for entry in dias_semana:
            dia_nombre = DIAS[datetime.strptime(entry["fecha"], "%Y-%m-%d").weekday()]
            dias_lines.append(f"  {dia_nombre}: {entry['resumen']}")
        dias_txt = "\n\nCronologia de la semana:\n" + "\n".join(dias_lines)

    # Trackers
    trackers_txt = ""
    for t in rastreadores:
        tid = t["id"]
        v_sem = rastreo_sem.get(tid, 0)
        v_mes = rastreo_mes.get(tid, 0)
        meta = t.get("meta_semanal")
        unidad = t.get("unidad", "")
        unidad_txt = f" {unidad}" if unidad else ""

        if meta:
            pct = min(100, int(v_sem / meta * 100)) if meta > 0 else 0
            trackers_txt += f"📊 {t['nombre']}: {v_sem}{unidad_txt} sem ({pct}% meta) | {v_mes}{unidad_txt} mes\n"
        else:
            trackers_txt += f"📊 {t['nombre']}: {v_sem}{unidad_txt} sem | {v_mes}{unidad_txt} mes\n"

    return f"""📊 Resumen Semanal — {nombre}
─ {"─" * 24}
{trackers_txt if trackers_txt else "  (Sin trackers)"}
💸 Gastos: {gasto_sem:,} sem | {gasto_mes:,} mes
📌 Pendientes: {len(pendientes)}
📝 Notas: {len(notas)}
{dias_txt}"""


# ============================================================
#  RESET ONBOARDING (para /reset)
# ============================================================
def reset_onboarding() -> str:
    """Resetea el onboarding por completo."""
    profile = load_profile()
    DEFAULT_PROFILE["zona_horario_offset"] = profile.get("zona_horario_offset", -5)
    save_profile(DEFAULT_PROFILE)
    return "🔄 Onboarding reseteado. Escribe algo para empezar de nuevo."


# ============================================================
#  AYUDA
# ============================================================
def get_ayuda() -> str:
    """Retorna mensaje de ayuda con comandos disponibles."""
    return """🤖 Comandos de Z
──────────────────
📊 /horario — Ver cronograma de hoy
💰 /finanzas — Resumen de rastreo y gastos
📋 /pendientes — Ver pendientes
📋 /pendiente [texto] — Agregar pendiente
✅ /done [num] — Completar pendiente
🎯 /hitos — Ver hitos proximos
✅ /hito [id] — Completar hito
📊 /resumen — Resumen semanal
📈 /mensual — Analisis mensual (IA)
💬 /reset — Reiniciar onboarding

O simplemente escribe y hablamos. 💬"""
