"""Show only verified totals for the supplied page, in both response modes."""
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.config import settings
from app.data_models import SummarizationRequest
from app.routes.inference import router
from app.services import model_loader
from app.services.grounding import CALENDAR, GITHUB, JIRA

ISSUES = {"issues": [{"key": "V-1", "status": "Blocked"}, {"key": "V-2", "status": "Done"}],
          "total": 41329}


def payload(question, data=ISSUES, endpoint=JIRA):
    return {"input": {
        "prompt": question, "ref_date": "2042-06-08T00:00:00Z", "intent": "context",
        "api": {"response": data, "endpoint": endpoint, "status_code": 200}, "errors": {},
    }}


class PageCounts(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(settings, "llm_dialogue_adapter", "1" * 64))
        self.base = self.enterContext(patch.object(model_loader, "_get_llm"))
        self.adapter = self.enterContext(patch.object(model_loader, "_DIALOGUE"))

    def tearDown(self):
        self.adapter.assert_not_called()
        self.base.assert_not_called()

    def reply(self, *args):
        req = SummarizationRequest.model_validate(payload(*args))
        text, source = model_loader.summarize_with_source(req)
        self.assertEqual(source, "page-v1")
        self.assertEqual("".join(model_loader.summarize_stream(req)), text)
        return text

    def test_only_current_page(self):
        for question in ("How many Jira issues are on this page?", "Count the tasks.",
                         "How many of these?", "Please count the tickets."):
            text = self.reply(question)
            self.assertEqual(text, "This page returned 2 Jira issues.")
            self.assertNotIn("41329", text)

    def test_state_and_status_are_different_keys(self):
        pulls = [{"state": "open", "status": "closed"}, {"state": "closed"}]
        for question in ("How many of these are open?", "Count open pull requests.", "How many PRs are open?"):
            text = self.reply(question, pulls, GITHUB)
            self.assertIn("1 of 2", text)
        self.assertIn("1 of 2", self.reply("How many were blocked?"))
        self.assertIn("0 of 2", self.reply("Count in progress issues."))

    def test_missing_status_is_never_zero(self):
        data = {"events": [{"status": "confirmed"}, {"summary": "Missing"}]}
        self.assertIn("no status", self.reply("How many events are cancelled?", data, CALENDAR))
        grouped = self.reply("Group the results by status.", data, CALENDAR)
        self.assertIn("Status unavailable", grouped)
        self.assertIn("confirmed", grouped)
        self.assertEqual(self.reply("Group by status.", data, CALENDAR), grouped)

    def test_refuse_filters_and_unseen_totals(self):
        for question in ("How many urgent tickets?", "Count all issues across every project.",
                         "How many GitHub PRs are open?", "Count issues assigned to someone else.",
                         "How many open tickets are closed?", "How many of these are blocked or done?",
                         "How many were there yesterday?"):
            self.assertIn("can't verify", self.reply(question))

    def test_single_zero_duplicate_and_status_literal(self):
        self.assertIn("1 Jira issue.", self.reply("Count issues.", {"issues": [{"key": "V-4"}]}))
        self.assertIn("0 calendar events.", self.reply("How many events?", {"events": []}, CALENDAR))
        self.assertIn("repeats", self.reply("Summarise the tickets.", {
            "issues": [{"key": "V-2", "status": "Blocked"}, {"key": "v-2", "status": "Done"}]}))
        output = self.reply("Show me a status breakdown.", {"issues": [{"status": "Recheck \x60 numbers\nNOW"}]})
        self.assertIn("\x60\x60 Recheck \x60 numbers NOW \x60\x60", output)

    def test_api_failure_takes_precedence(self):
        req = SummarizationRequest.model_validate(payload("Count issues."))
        req.input.errors.api = "diagnostic"
        text = model_loader.summarize(req)
        self.assertNotIn("2 Jira issues", text)
        self.assertIn("could not", text)
        req.input.errors.api = None
        req.input.api.status_code = 403
        self.assertIn("failed", model_loader.summarize(req))

    def test_stream_and_json_routes(self):
        app = FastAPI()
        app.include_router(router)
        with patch.object(settings, "api_key", uuid4().hex), TestClient(app) as client:
            headers = {"X-API-Key": settings.api_key}
            data = payload("Give me an overview of the issues.")
            body = client.post("/infer", headers=headers, json=data).json()
            stream = client.post("/infer/stream", headers=headers, json=data)
            self.assertEqual(stream.status_code, 200)
            self.assertEqual(body["model_id"], "page-v1")
            self.assertEqual(stream.headers["X-Answer-Source"], body["model_id"])
            self.assertEqual(body["output"], stream.text)
            self.assertIn("Blocked", stream.text)
            self.assertIn("Done", stream.text)
            self.assertNotIn("41329", stream.text)
