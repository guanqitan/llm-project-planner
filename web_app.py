import json
import mimetypes
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.machinery import SourceFileLoader
from pathlib import Path
from urllib.parse import unquote


BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
agents = SourceFileLoader("agents_module", str(BASE_DIR / "agents.py")).load_module()


def json_response(handler, status, payload):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def read_json(handler):
    content_length = int(handler.headers.get("Content-Length", "0"))
    if content_length <= 0:
        return {}
    raw_body = handler.rfile.read(content_length)
    return json.loads(raw_body.decode("utf-8"))


def result_to_dict(result):
    return {
        "title": result.title,
        "url": result.url,
        "snippet": result.snippet,
        "excerpt": result.excerpt,
    }


class AppHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f"[web] {self.address_string()} - {fmt % args}")

    def do_GET(self):
        path = unquote(self.path.split("?", 1)[0])
        if path == "/":
            path = "/index.html"

        if path == "/api/health":
            json_response(self, 200, {"ok": True})
            return

        static_path = (WEB_DIR / path.lstrip("/")).resolve()
        if not str(static_path).startswith(str(WEB_DIR.resolve())) or not static_path.is_file():
            self.send_error(404)
            return

        content_type = mimetypes.guess_type(static_path.name)[0] or "application/octet-stream"
        body = static_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        try:
            payload = read_json(self)
            if self.path == "/api/analyze":
                self.handle_analyze(payload)
            elif self.path == "/api/research":
                self.handle_research(payload)
            elif self.path == "/api/generate":
                self.handle_generate(payload)
            else:
                json_response(self, 404, {"error": "接口不存在。"})
        except Exception as exc:
            traceback.print_exc()
            json_response(self, 500, {"error": str(exc)})

    def handle_analyze(self, payload):
        question = agents.clean_text(payload.get("question"))
        if not question:
            json_response(self, 400, {"error": "请输入课堂项目要求。"})
            return

        requirement = agents.requirement_agent(question)
        topic_answer = agents.topic_agent(requirement)
        candidates = agents.extract_candidate_topics(topic_answer)

        json_response(
            self,
            200,
            {
                "requirement": requirement,
                "topicAnswer": topic_answer,
                "candidates": candidates,
            },
        )

    def handle_research(self, payload):
        topic = agents.clean_text(payload.get("topic"))
        if not topic:
            json_response(self, 400, {"error": "请先确认最终选题。"})
            return

        requirement = agents.clean_text(payload.get("requirement"))
        topic_answer = agents.clean_text(payload.get("topicAnswer"))
        query_plan = agents.search_query_agent(topic, topic_answer, requirement)
        results = agents.research_topic(topic, search_queries=query_plan["search_queries"])
        display_materials = agents.format_research_materials(results)
        prompt_materials = agents.format_research_materials(
            results,
            summary_limit=agents.PROMPT_SUMMARY_CHARS,
            max_items=agents.PROMPT_RESEARCH_ITEMS,
        )

        json_response(
            self,
            200,
            {
                "technicalPoints": query_plan["technical_points"],
                "searchQueries": query_plan["search_queries"],
                "results": [result_to_dict(result) for result in results],
                "displayMaterials": display_materials,
                "promptMaterials": prompt_materials,
            },
        )

    def handle_generate(self, payload):
        question = agents.clean_text(payload.get("question"))
        final_topic = agents.clean_text(payload.get("finalTopic"))
        requirement = agents.clean_text(payload.get("requirement"))
        topic_answer = agents.clean_text(payload.get("topicAnswer"))
        research_materials = agents.clean_text(payload.get("researchMaterials"))

        if not all([question, final_topic, requirement, topic_answer, research_materials]):
            json_response(self, 400, {"error": "缺少生成方案所需的信息。"})
            return

        critique = agents.critique_agent(
            f"最终选题：{final_topic}\n\n候选选题：{topic_answer}\n\n检索资料：\n{research_materials}"
        )
        plan = agents.plan_agent(question, final_topic, requirement, topic_answer, critique, research_materials)

        json_response(self, 200, {"critique": critique, "plan": plan})


def run(host="127.0.0.1", port=8000):
    server = ThreadingHTTPServer((host, port), AppHandler)
    print(f"网页已启动：http://{host}:{port}")
    print("按 Ctrl+C 停止服务。")
    server.serve_forever()


if __name__ == "__main__":
    run()
