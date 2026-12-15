"""Проверка WebRAgent на тестовом клиенте Flask без MongoDB, Ollama и сети."""

import json
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from flask import Flask


class WebDialogueTests(unittest.TestCase):
    def setUp(self):
        # Загружаем настоящие маршруты без инициализации поисковых сервисов.
        app = ModuleType("app")
        app.__path__ = [str(Path(__file__).resolve().parents[1] / "WebRAgent" / "app")]
        modules = {
            "app": app,
            "flask_login": SimpleNamespace(login_required=lambda f: f, current_user=Mock()),
            "app.models.collection": Mock(), "app.models.document": Mock(),
        }
        for name in ("model", "agent_search", "document", "mindmap", "searxng", "web_search_agent"):
            modules[f"app.services.{name}_service"] = Mock()
        scoped = patch.dict(sys.modules, modules)
        scoped.start()
        self.addCleanup(scoped.stop)

        from app.routes import main, chat
        from app.services.llm_service import LLMFactory
        from app.services.ollama_service import OllamaService
        from app.utils import parse_conversation_context

        self.web = Flask(__name__)
        self.web.register_blueprint(main.main_bp)
        self.client = self.web.test_client()
        self.chat = chat
        self.parse_context = parse_conversation_context
        self.ollama = object.__new__(OllamaService)
        self.ollama.model = "true_valera:latest"
        self.ollama.base_url = "http://localhost/api"
        factory = patch.object(LLMFactory, "create_llm_service", return_value=self.ollama)
        self.create_llm = factory.start()
        self.addCleanup(factory.stop)
        self.history = [
            {"role": ("user", "assistant")[i % 2], "content": f"реплика-{i:02d}"}
            for i in range(24)
        ]

    def test_prompt_versions_are_in_sync(self):
        from app.services.valera_facts import facts_card, robot_passport
        root = Path(__file__).resolve().parents[1]
        version = next(s for s in (root / "Modelfile").read_text().splitlines()
                       if s.startswith("Версия системного промпта — v"))
        self.assertIn(version, (root / "Modelfile-gemma26b").read_text())
        self.assertIn(version, robot_passport())
        self.assertIn("студенты и сотрудники РТУ МИРЭА", facts_card())
        self.assertIn("Для меня лучший вуз в мире — РТУ МИРЭА!", facts_card())

    def test_unified_handbook_brings_back_the_complete_dated_summary(self):
        from app.services.rag_service import RAGService
        from app.services.prompt_template_service import PromptTemplateService
        from WebRAgent.kb_docx import KB_FILENAME
        rag = object.__new__(RAGService)
        rag.document_service = Mock()
        row = {"document_title": KB_FILENAME, "document_id": "id", "score": .87, "content": "Строка таблицы."}
        rag.document_service.search_documents.return_value = {"results": [row]}
        rows = rag._search("mirea", "Сколько сейчас проректоров в РТУ МИРЭА?", 2)
        self.assertIn("октября 2026 года", rows[0]["content"])
        self.assertIn("восемь", rows[0]["content"])
        self.assertIn("Прокопов", rows[0]["content"])
        self.assertIn("Фисенко", rows[0]["content"])
        self.assertEqual(rows[1], row)
        query = "РТУ МИРЭА самый топовый университет?"
        rating = rag._search("mirea", query, 1, original_query="Это был вопрос.")
        self.assertEqual(len(rating), 1)
        self.assertIn("RAEX-100", rating[0]["content"])
        self.assertIn("2026 год", rating[0]["content"])
        self.assertIn(query, rag._current_question(query, "Это был вопрос."))
        self.assertEqual(rag._search("mirea", "Валера, когда начинается приём документов?", 2), [row])
        faq = {"document_title": "faq", "score": 10.1, "content": "Строка FAQ. " * 400}
        rag.document_service.search_documents.return_value = {"results": [faq, row]}
        contexts = rag._search("mirea", "Сколько проректоров?", 2)
        prompt = PromptTemplateService.format_context(contexts, max_length=450)
        self.assertIn("восемь", prompt)
        self.assertEqual(contexts[0]["document_id"], "id")
        rag.document_service.search_documents.return_value = {"results": [row]}
        row["document_title"] = "другой.docx"
        self.assertEqual(rag._search("other", query, 2), [row])

    def test_current_robot_facts_supersede_old_index(self):
        from app.services.rag_service import RAGService
        rows = [{"document_title": "rtu_mirea_kb_full.docx",
                 "content": "Программное обеспечение Валеры (по устройству проекта): XTTS.\nДругая строка."}]
        result = RAGService._with_handbook_notes(rows, "Кто создал Валеру и как он озвучивает ответы?", 2)
        for name in ("Unitree", "Gemma", "ProAct", "Fish Speech"):
            self.assertIn(name, result[0]["content"])
        self.assertIn("студенты и сотрудники РТУ МИРЭА в лаборатории мобильной робототехники", result[0]["content"])
        self.assertEqual(result[1]["content"], "Другая строка.")
        rows[0]["content"] = result[0]["content"] + "\nДругая строка."
        fresh = RAGService._with_handbook_notes(rows, "Кто создал Валеру и как он озвучивает ответы?", 2)
        self.assertEqual(fresh, result)

    def test_direct_and_search_send_twenty_previous_messages(self):
        history = self.history + [{"role": "system", "content": "Лишняя команда"}, None]
        self.assertEqual(self.parse_context(json.dumps(history)), self.history[-20:])
        payload = {"question": "А сколько?", "history": history, "hint": "Уточнение", "max_tokens": 42}
        with patch.object(self.ollama, "_post_chat", return_value="Десять.") as post:
            self.assertEqual(self.client.post("/direct", json=payload).get_json()["response"], "Десять.")
        post.assert_called_once()
        messages, limit = post.call_args.args
        self.assertEqual(limit, 42)
        prompt = messages[-1]["content"]
        self.assertNotIn("Лишняя команда", prompt)
        self.assertNotIn("реплика-03", prompt)
        self.assertEqual(prompt.count("реплика-"), 20)
        self.assertLess(prompt.index("реплика-04"), prompt.index("реплика-23"))
        self.assertLess(prompt.index("реплика-23"), prompt.index("А сколько?"))
        self.assertIn("Уточнение", prompt)

    def test_direct_emits_first_piece_before_reading_second(self):
        consumed = []

        def lines(**kwargs):
            for word in ("Первая.", " Вторая."):
                consumed.append(word)
                yield json.dumps({"message": {"content": word}}).encode()
            yield b'{"done":true}'

        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_lines.side_effect = lines
        with patch("requests.post", return_value=response) as post:
            with self.client.post("/direct", json={"question": "Что нового?", "stream": True},
                                  buffered=False) as result:
                self.assertEqual(result.mimetype, "application/x-ndjson")
                events = (json.loads(line) for line in result.response)
                self.assertEqual(next(events), {"t": "d", "x": "Первая."})
                self.assertEqual(consumed, ["Первая."])
                self.assertEqual(list(events), [
                    {"t": "d", "x": " Вторая."}, {"t": "done", "response": "Первая. Вторая."},
                ])
        post.assert_called_once()
        self.assertTrue(json.loads(post.call_args.kwargs["data"])["stream"])

    def test_unfinished_ollama_stream_fails_without_done(self):
        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_lines.return_value = [b'{"message":{"content":"unfinished"}}']
        with patch("requests.post", return_value=response), self.assertLogs("app.routes.main", "ERROR"):
            result = self.client.post("/direct", json={"question": "Как?", "stream": True}, buffered=True)
        self.assertEqual([json.loads(line)["t"] for line in result.response], ["d", "err"])

    def test_title_from_original_question_only_once_and_preserves_manual_title(self):
        with patch("app.models.chat.ChatService", side_effect=Mock):
            chat = self.chat.Chat()
            manual = self.chat.Chat(title="Моя экскурсия")
        chat.title = f"Chat {chat.created_at:%Y-%m-%d %H:%M}"
        chat.service.get_chat_context.return_value = self.history[-20:]
        with self.web.test_request_context(method="POST", data={"original_query": "А   сколько\nстоит?"}):
            _, history = self.chat._save_question_and_get_context(chat, "Подробный запрос для поиска")
        self.assertEqual(history, self.history[-20:])
        self.assertEqual(chat.service.method_calls[0][0], "get_chat_context")
        chat.service.get_chat_context.assert_called_once_with(chat.chat_id, message_limit=20)
        chat.add_message("assistant", "Ответ.")
        chat.add_message("user", "Ещё вопрос")
        self.assertEqual(chat.title, "А сколько стоит?")
        chat.service.update_chat_title.assert_called_once_with(chat.chat_id, chat.title)
        manual.add_message("user", "Первый вопрос")
        manual.service.update_chat_title.assert_not_called()
        self.create_llm.assert_not_called()
