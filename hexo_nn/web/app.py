"""Flask web UI — play, train, evaluate, punish-test, Orca benchmark."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, tostring

from flask import Flask, Response, jsonify, request, send_from_directory

from hexo_nn.web.eval_jobs import EvalJobManager
from hexo_nn.web.game import GameStore
from hexo_nn.web.training_manager import TrainingManager

STATIC = Path(__file__).parent / "static"
ROOT = Path(__file__).resolve().parents[2]

store = GameStore()
training = TrainingManager()
eval_jobs = EvalJobManager()

# SPA page paths (all serve index.html)
SPA_PAGES = ("play", "train", "evaluate", "punish", "benchmark", "about")


def create_app(base_url: str = "http://127.0.0.1:8765") -> Flask:
    app = Flask(__name__, static_folder=str(STATIC))
    app.config["BASE_URL"] = base_url.rstrip("/")

    # --- Sitemap ---

    @app.get("/sitemap.xml")
    def sitemap() -> Response:
        urlset = Element("urlset")
        urlset.set("xmlns", "http://www.sitemaps.org/schemas/sitemap/0.9")
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        paths = [
            ("/", "daily", "1.0"),
            ("/play", "daily", "0.9"),
            ("/train", "daily", "0.8"),
            ("/evaluate", "weekly", "0.8"),
            ("/punish", "weekly", "0.7"),
            ("/benchmark", "weekly", "0.9"),
            ("/about", "monthly", "0.5"),
        ]
        base = app.config["BASE_URL"]
        for path, freq, prio in paths:
            url = SubElement(urlset, "url")
            SubElement(url, "loc").text = f"{base}{path}"
            SubElement(url, "lastmod").text = now
            SubElement(url, "changefreq").text = freq
            SubElement(url, "priority").text = prio
        xml = b'<?xml version="1.0" encoding="UTF-8"?>\n' + tostring(
            urlset, encoding="utf-8"
        )
        return Response(xml, mimetype="application/xml")

    # --- SPA ---

    @app.get("/")
    def index():
        return send_from_directory(STATIC, "index.html")

    def _register_spa(page: str) -> None:
        def view():
            return send_from_directory(STATIC, "index.html")

        view.__name__ = f"spa_{page}"
        app.get(f"/{page}")(view)

    for _page in SPA_PAGES:
        _register_spa(_page)

    @app.get("/style.css")
    def css():
        return send_from_directory(STATIC, "style.css")

    @app.get("/app.js")
    def js():
        return send_from_directory(STATIC, "app.js")

    # --- Game API ---

    @app.post("/api/game/new")
    def game_new():
        data = request.get_json(silent=True) or {}
        session = store.create(
            mode=data.get("mode", "human"),
            human_player=int(data.get("human_player", 1)),
            bot_sims=int(data.get("bot_sims", 80)),
            use_tactics=bool(data.get("use_tactics", True)),
            opponent_name=data.get("opponent", "heuristic"),
            blunder_rate=float(data.get("blunder_rate", 0.35)),
            slip_rate=float(data.get("slip_rate", 0.5)),
        )
        return jsonify(session.start_with_bot_opening())

    @app.get("/api/game/<session_id>")
    def game_get(session_id: str):
        session = store.get(session_id)
        if not session:
            return jsonify({"error": "Session not found"}), 404
        return jsonify(session.state())

    @app.post("/api/game/<session_id>/move")
    def game_move(session_id: str):
        session = store.get(session_id)
        if not session:
            return jsonify({"error": "Session not found"}), 404
        data = request.get_json(silent=True) or {}
        try:
            q, r = int(data["q"]), int(data["r"])
        except (KeyError, TypeError, ValueError):
            return jsonify({"error": "Need q and r"}), 400
        try:
            return jsonify(session.play_human(q, r))
        except ValueError as e:
            return jsonify({"error": str(e)}), 400

    @app.post("/api/game/<session_id>/tick")
    def game_tick(session_id: str):
        session = store.get(session_id)
        if not session:
            return jsonify({"error": "Session not found"}), 404
        return jsonify(session.tick_watch())

    @app.get("/api/game/<session_id>/analyze")
    def game_analyze(session_id: str):
        session = store.get(session_id)
        if not session:
            return jsonify({"error": "Session not found"}), 404
        return jsonify(session.bot().analyze(session.game))

    @app.delete("/api/game/<session_id>")
    def game_delete(session_id: str):
        store.delete(session_id)
        return jsonify({"ok": True})

    # --- Training API ---

    @app.get("/api/training/status")
    def training_status():
        return jsonify(training.status())

    @app.post("/api/training/start")
    def training_start():
        data = request.get_json(silent=True) or {}
        result = training.start(
            config=data.get("config", "standard"),
            iterations=int(data.get("iterations", 10_000)),
            games_per_iter=int(data.get("games_per_iter", 20)),
            mcts_sims=int(data.get("mcts_sims", 50)),
            workers=int(data.get("workers", 2)),
            fresh=bool(data.get("fresh", False)),
        )
        return jsonify(result), 200 if result.get("ok") else 409

    @app.post("/api/training/stop")
    def training_stop():
        return jsonify(training.stop())

    # --- Evaluation API ---

    @app.get("/api/eval/jobs")
    def eval_list():
        return jsonify({"jobs": eval_jobs.list_jobs()})

    @app.get("/api/eval/jobs/<job_id>")
    def eval_get(job_id: str):
        job = eval_jobs.get(job_id)
        if not job:
            return jsonify({"error": "Job not found"}), 404
        return jsonify(eval_jobs._job_dict(job))

    @app.post("/api/eval/arena")
    def eval_arena():
        data = request.get_json(silent=True) or {}
        opponents = data.get("opponents", ["semi-random", "sloppy", "heuristic"])
        job = eval_jobs.start_arena(
            hexo_sims=int(data.get("hexo_sims", 120)),
            games=int(data.get("games", 10)),
            opponents=opponents,
            checkpoint=data.get("checkpoint"),
            use_tactics=bool(data.get("use_tactics", True)),
            blunder_rate=float(data.get("blunder_rate", 0.35)),
            slip_rate=float(data.get("slip_rate", 0.5)),
        )
        return jsonify({"job_id": job.id})

    @app.post("/api/eval/punish")
    def eval_punish():
        data = request.get_json(silent=True) or {}
        job = eval_jobs.start_punish(
            hexo_sims=int(data.get("hexo_sims", 120)),
            games=int(data.get("games", 20)),
            opponent=data.get("opponent", "semi-random"),
            checkpoint=data.get("checkpoint"),
            blunder_rate=float(data.get("blunder_rate", 0.35)),
            slip_rate=float(data.get("slip_rate", 0.5)),
            blunder_at=int(data.get("blunder_at", 8)),
        )
        return jsonify({"job_id": job.id})

    @app.post("/api/eval/orca")
    def eval_orca():
        data = request.get_json(silent=True) or {}
        job = eval_jobs.start_orca_benchmark(
            hexo_sims=int(data.get("hexo_sims", 80)),
            orca_sims=int(data.get("orca_sims", 200)),
            games=int(data.get("games", 10)),
            checkpoint=data.get("checkpoint"),
            use_tactics=bool(data.get("use_tactics", True)),
        )
        return jsonify({"job_id": job.id})

    @app.get("/api/meta")
    def meta():
        ckpt = training._latest_checkpoint()
        return jsonify(
            {
                "checkpoint": ckpt,
                "strategies": [
                    {
                        "id": "semi-random",
                        "name": "Semi-random",
                        "desc": "Mostly heuristic, ~35% random blunders",
                    },
                    {
                        "id": "sloppy",
                        "name": "Sloppy",
                        "desc": "Often picks from the weak half of moves",
                    },
                    {
                        "id": "blunder",
                        "name": "Blunder",
                        "desc": "One intentional worst move mid-game",
                    },
                    {
                        "id": "heuristic",
                        "name": "Heuristic",
                        "desc": "C engine move scoring (no NN)",
                    },
                    {
                        "id": "orca",
                        "name": "Orca",
                        "desc": "Community AlphaZero bot (reference)",
                    },
                ],
                "tactics": [
                    "Instant win detection",
                    "Forced block / reply",
                    "Threat sequences (depth search)",
                    "Fork detection (3+ winning cells)",
                    "NN situational value",
                ],
            }
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Hexo NN — unified web host")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--train",
        action="store_true",
        help="Start background training on launch",
    )
    parser.add_argument(
        "--no-train",
        action="store_true",
        help="Do not auto-start training (default)",
    )
    args = parser.parse_args()

    base_url = f"http://{args.host}:{args.port}"
    app = create_app(base_url=base_url)

    if args.train and not args.no_train:
        print("Starting training:", training.start())

    print(f"Hexo NN host → {base_url}")
    print(f"  Sitemap    → {base_url}/sitemap.xml")
    print(f"  Play       → {base_url}/play")
    print(f"  Train      → {base_url}/train")
    print(f"  Evaluate   → {base_url}/evaluate")
    print(f"  Punish     → {base_url}/punish")
    print(f"  vs Orca    → {base_url}/benchmark")
    app.run(host=args.host, port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
