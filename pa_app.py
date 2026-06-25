"""
pa_app.py — Webhook Flask para asistente personal Telegram.
Generico, sin datos hardcodeados. Todo sale de profile.json via ai_core.
"""

import logging
import os
import requests
from flask import Flask, request
from ai_core import (
    chat, generate_reminder, load_profile, save_profile,
    get_chat_id, set_chat_id, get_cron_jobs,
    get_horario_hoy, get_pendientes, get_finanzas,
    get_resumen_semanal, get_analisis_mensual,
    get_hitos, completar_hito, get_ayuda,
    registrar_valor, agregar_gasto, agregar_pendiente, completar_pendiente,
    en_silencio,
)

logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
log = logging.getLogger(__name__)
app = Flask(__name__)
BOT_TOKEN = os.environ.get("BOT_TOKEN", "")
SECRET_TOKEN = os.environ.get("SECRET_TOKEN", "")
TG = f"https://api.telegram.org/bot{BOT_TOKEN}"


def tg_send(chat_id, text):
    try:
        requests.post(f"{TG}/sendMessage", json={"chat_id": chat_id, "text": text}, timeout=10)
    except Exception as e:
        log.error("tg_send: %s", e)


def _n():
    return load_profile().get("nombre", "") or "usuario"


COMANDOS = (
    "/horario — Cronograma de hoy\n"
    "/pendientes — Ver tareas pendientes\n"
    "/pendiente [tarea] — Agregar tarea\n"
    "/listo [n] — Completar tarea\n"
    "/registrar [tracker] [valor] — Registrar valor\n"
    "/gasto [monto] [concepto] — Registrar gasto\n"
    "/finanzas — Resumen financiero\n"
    "/resumen — Resumen semanal\n"
    "/analisis — Analisis mensual con IA\n"
    "/hitos — Ver hitos\n"
    "/hitolisto [id] — Completar hito\n"
    "/perfil — Ver tu perfil\n"
    "/ayuda — Lista de comandos\n"
    "/cron — URLs de cron jobs\n"
    "/reset — Reiniciar conversacion\n\n"
    "O simplemente escribe y hablamos."
)


@app.route("/ping")
def ping():
    return "pong"


@app.route("/remind/<secret>/<slot_id>")
def remind(secret, slot_id):
    if secret != SECRET_TOKEN:
        return "forbidden", 403
    if en_silencio():
        return "silence", 200
    cid = get_chat_id()
    if not cid:
        return "no chat_id", 200
    try:
        if slot_id == "weekly_summary":
            msg = get_resumen_semanal()
        else:
            msg = generate_reminder(slot_id)
        if msg and msg != "SKIP":
            tg_send(cid, msg)
    except Exception as e:
        log.error("remind %s: %s", slot_id, e)
    return "ok", 200


@app.route("/webhook/<secret>", methods=["POST"])
def webhook(secret):
    if secret != SECRET_TOKEN:
        return "forbidden", 403
    data = request.get_json(silent=True) or {}
    msg = data.get("message", {})
    text = (msg.get("text") or "").strip()
    cid = msg.get("chat", {}).get("id")
    if not text or not cid:
        return "ok", 200
    if not get_chat_id():
        set_chat_id(cid)
    reply = dispatch(text)
    if reply:
        tg_send(cid, reply)
    return "ok", 200


def dispatch(text):
    parts = text.split()
    cmd, args = parts[0].lower(), parts[1:]

    if cmd == "/start":
        r = f"Hola {_n()}!\n"
        if not load_profile().get("onboarding_completado"):
            r = chat(text)
        return r + COMANDOS
    if cmd == "/horario":
        return get_horario_hoy()
    if cmd == "/pendientes":
        return get_pendientes()
    if cmd == "/pendiente":
        if not args:
            return "Uso: /pendiente [descripcion]"
        return agregar_pendiente(" ".join(args))
    if cmd == "/listo":
        if not args:
            return get_pendientes()
        try:
            return completar_pendiente(int(args[0]))
        except ValueError:
            return "Uso: /listo [numero]"
    if cmd == "/registrar":
        return _cmd_registrar(args)
    if cmd == "/gasto":
        if len(args) < 2:
            return "Uso: /gasto [monto] [concepto]"
        try:
            return agregar_gasto(int(args[0]), " ".join(args[1:]))
        except ValueError:
            return "El monto debe ser un numero."
    if cmd == "/finanzas":
        return get_finanzas()
    if cmd == "/analisis":
        return get_analisis_mensual()
    if cmd == "/resumen":
        return get_resumen_semanal()
    if cmd == "/hitos":
        return get_hitos()
    if cmd == "/hitolisto":
        return completar_hito(args[0]) if args else "Uso: /hitolisto [id]"
    if cmd == "/ayuda":
        return get_ayuda()
    if cmd == "/perfil":
        return _cmd_perfil()
    if cmd == "/cron":
        return _cmd_cron()
    if cmd == "/reset":
        p = load_profile()
        p["conversation_history"] = []
        save_profile(p)
        return "Conversacion reiniciada."
    return chat(text)


def _find_tracker(nombre, trackers):
    nl = nombre.lower()
    for t in trackers:
        if t["id"].lower() == nl:
            return t["id"]
    for t in trackers:
        if nl in t["nombre"].lower():
            return t["id"]
    return None


def _cmd_registrar(args):
    if not args:
        return "Uso: /registrar [id_tracker] [valor]\nEj: /registrar horas 3"
    profile = load_profile()
    trackers = profile.get("rastreadores", [])

    if len(args) == 1:
        try:
            valor = float(args[0])
        except ValueError:
            tid = _find_tracker(args[0], trackers)
            return f"Uso: /registrar {args[0]} [valor]" if tid else "Uso: /registrar [id_tracker] [valor]"
        if len(trackers) == 1:
            return registrar_valor(trackers[0]["id"], valor)
        ids = ", ".join(f"{t['id']} ({t['nombre']})" for t in trackers)
        return f"Tienes varios trackers:\n{ids}"

    tid = _find_tracker(args[0], trackers)
    if not tid:
        ids = ", ".join(f"{t['id']} ({t['nombre']})" for t in trackers)
        return f"Tracker '{args[0]}' no encontrado.\nDisponibles: {ids}"
    try:
        valor = float(args[1])
    except ValueError:
        return "El valor debe ser un numero."
    return registrar_valor(tid, valor)


def _cmd_perfil():
    p = load_profile()
    nombre = p.get("nombre", "") or "usuario"
    lines = [f"👤 Perfil de {nombre}", "─" * 28]
    if p.get("descripcion"):
        lines.append(f"\n{p['descripcion']}")
    cfg = p.get("config", {})
    if cfg:
        lines.append("\n📋 Contexto:")
        for k, v in cfg.items():
            if v:
                lines.append(f"  • {k}: {v}")
    trackers = p.get("rastreadores", [])
    if trackers:
        din = p.get("dinamico", {})
        sem, mes = din.get("rastreo_semanal", {}), din.get("rastreo_mensual", {})
        lines.append("\n📊 Rastreadores:")
        for t in trackers:
            tid = t["id"]
            u = f" {t.get('unidad', '')}" if t.get("unidad") else ""
            vs, vm = sem.get(tid, 0), mes.get(tid, 0)
            meta = t.get("meta_semanal")
            if meta and meta > 0:
                pct = min(100, int(vs / meta * 100))
                lines.append(f"  • {t['nombre']}: {vs}{u} sem ({pct}%) | {vm}{u} mes")
            else:
                lines.append(f"  • {t['nombre']}: {vs}{u} sem | {vm}{u} mes")
    slots = p.get("horario", {}).get("normal", [])
    if slots:
        lines.append(f"\n🗓 Horario ({len(slots)} slots)")
        for s in slots[:5]:
            lines.append(f"  {s.get('icono', '📌')} {s.get('hora', '')} {s.get('actividad', '')}")
        if len(slots) > 5:
            lines.append(f"  ... +{len(slots) - 5} mas")
    hitos = p.get("hitos", [])
    if hitos:
        done = set(p.get("dinamico", {}).get("hitos_completados", []))
        pend = sum(1 for h in hitos if h["id"] not in done)
        if pend:
            lines.append(f"\n🎯 Hitos pendientes: {pend}")
    tz = p.get("zona_horario_offset", "?")
    tz_txt = f"UTC{tz:+}" if isinstance(tz, (int, float)) else str(tz)
    lines.append(f"\n🕐 Zona horaria: {tz_txt}")
    return "\n".join(lines)


def _cmd_cron():
    jobs = get_cron_jobs(SECRET_TOKEN)
    if not jobs:
        return "Sin slots configurados para cron."
    lines = ["⏰ URLs para cron-job.org", "─" * 32]
    for j in jobs:
        lines.append(f"{j['icono']} {j['hora_local']} ({j['hora_utc']}) — {j['descripcion']}")
        lines.append(f"  {j['url']}")
    lines.append(f"\nTotal: {len(jobs)} jobs")
    return "\n".join(lines)