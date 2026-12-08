"""Offline unit tests for Feishu notifier, card builder, and free-model fallback."""

import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

import requests

import github_trending_bot as bot


PRIMARY = "https://primary.invalid/webhook/primary-token"
SECOND = "https://second.invalid/webhook/second-token"


def mock_response(body=None, error=None):
    result = Mock()
    result.raise_for_status.side_effect = error
    result.json.return_value = {"code": 0} if body is None else body
    return result


class FeishuNotifierTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch(
            "requests.sessions.Session.request",
            side_effect=AssertionError("Network is forbidden in tests"),
        ))
        self.enterContext(patch.multiple(
            bot,
            FEISHU_WEBHOOK_URL=PRIMARY,
            FEISHU_EXTRA_WEBHOOK_URLS="",
            SILICONFLOW_API_KEY="test-only",
            LOG_ENABLED=True,
        ))
        self.post = self.enterContext(patch.object(bot.requests, "post", return_value=mock_response()))
        self.output = io.StringIO()
        self.enterContext(redirect_stdout(self.output))

    def assert_sanitized(self, *extra_secrets):
        output = self.output.getvalue()
        for secret in (PRIMARY, SECOND, "primary-token", "second-token", *extra_secrets):
            self.assertNotIn(secret, output)

    def test_single_and_multi_card_delivery(self):
        notifier = bot.FeishuNotifier()
        cards = [
            {"msg_type": "interactive", "card": {"header": {"title": {"tag": "plain_text", "content": "Card 1"}}}},
            {"msg_type": "interactive", "card": {"header": {"title": {"tag": "plain_text", "content": "Card 2"}}}},
        ]
        with patch.object(bot.time, "sleep"):
            self.assertTrue(notifier.send_cards(cards))
        self.assertEqual(self.post.call_count, 2)
        self.assert_sanitized()

    def test_extra_webhooks_and_sanitized_logs_on_failure(self):
        marker = "SECRET_BODY_MARKER"
        with patch.object(bot, "FEISHU_EXTRA_WEBHOOK_URLS", SECOND):
            self.post.side_effect = [mock_response({"code": 999, "msg": f"{PRIMARY} {marker}"}), mock_response({"StatusCode": 0})]
            self.assertFalse(bot.FeishuNotifier().send("Digest"))
        self.assertEqual([c.args[0] for c in self.post.call_args_list], [PRIMARY, SECOND])
        self.assert_sanitized(marker)

    def test_card_builder_produces_two_rich_cards(self):
        trending = [{
            "name": "demo/hot-agent",
            "author": "demo",
            "project_name": "hot-agent",
            "url": "https://github.com/demo/hot-agent",
            "description": "Fast AI agent",
            "language": "Python",
            "stars": 12500,
            "forks": 800,
            "today_stars": 1400,
            "formatted_stars": "12.5k",
            "formatted_forks": "800",
            "formatted_today_stars": "1.4k",
            "created_label": "3 天前发布 (11-25)",
            "ai_analysis": {
                "category": "AI Agent",
                "one_liner": "轻量级多智能体编排引擎",
                "highlights": ["支持零配置工具调用", "内建上下文压缩"],
                "audience": "AI 应用开发者",
            },
        }]
        new_repos = [{
            "name": "demo/fresh-star",
            "author": "demo",
            "project_name": "fresh-star",
            "url": "https://github.com/demo/fresh-star",
            "description": "Brand new Rust tool",
            "language": "Rust",
            "stars": 620,
            "forks": 30,
            "today_stars": 310,
            "formatted_stars": "620",
            "formatted_forks": "30",
            "formatted_today_stars": "310",
            "created_label": "2 天前发布 (11-26)",
            "ai_analysis": {
                "category": "开发效率",
                "one_liner": "极速终端代码检索器",
                "highlights": ["毫秒级索引百万行代码", "单二进制开箱即用"],
                "audience": "终端重度用户",
            },
        }]
        beautifier = bot.AgentSkillsBeautifier()
        cards = beautifier.build_cards(
            trending_repos=trending,
            new_repos=new_repos,
            overview={"hot_keywords": "AI Agent · Rust", "trend_summary": "AI 编排与终端工具持续领跑。"},
            model_info={"active_model": "Qwen/Qwen2.5-7B-Instruct", "fallback_triggered": True},
        )
        self.assertEqual(len(cards), 2)
        self.assertEqual(cards[0]["msg_type"], "interactive")
        self.assertEqual(cards[1]["msg_type"], "interactive")
        self.assertIn("已自动切换免费模型", json_str := str(cards[0]))
        self.assertIn("demo/hot-agent", json_str)
        self.assertIn("demo/fresh-star", str(cards[1]))

    def test_auto_fallback_to_free_model_on_quota_error(self):
        with patch.multiple(
            bot,
            SILICONFLOW_MODEL="deepseek-ai/DeepSeek-V3",
            SILICONFLOW_FREE_MODELS=["Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen3-8B"],
            USE_FREE_MODEL=False,
        ):
            summarizer = bot.SiliconFlowSummarizer()
            quota_err = RuntimeError("Error code: 402 - insufficient balance")
            ok_resp = Mock()
            ok_resp.choices = [Mock(message=Mock(content='{"category":"工具","one_liner":"测试","highlights":["亮点1"],"audience":"开发者"}'))]

            with patch.object(summarizer.client.chat.completions, "create", side_effect=[quota_err, ok_resp]) as create_mock:
                result = summarizer.analyze_project({
                    "name": "a/b",
                    "language": "Python",
                    "stars": 100,
                    "today_stars": 50,
                    "description": "test",
                })
            self.assertTrue(summarizer.fallback_triggered)
            self.assertEqual(summarizer.active_model, "Qwen/Qwen2.5-7B-Instruct")
            self.assertEqual(create_mock.call_count, 2)
            self.assertEqual(result["one_liner"], "测试")

    def test_dedup_skips_recent_unless_re_surged_and_backfills(self):
        now = bot.time.time()
        history = {
            "old/stable": {"ts": now - 3600, "stars": 1000},
            "old/resurge": {"ts": now - 3600, "stars": 1000},
        }
        candidates = [
            {"name": "old/stable", "stars": 1050},
            {"name": "old/resurge", "stars": 2000},
            {"name": "new/star", "stars": 600},
        ]
        picked = bot.select_with_dedup(candidates, limit=2, history=history, dedup_hours=48)
        self.assertEqual([r["name"] for r in picked], ["old/resurge", "new/star"])
        self.assertEqual(picked[0].get("surge_tag"), "持续暴涨")

        # 若需要 3 个则自动用被跳过项补齐
        picked_all = bot.select_with_dedup(candidates, limit=3, history=history, dedup_hours=48)
        self.assertEqual(len(picked_all), 3)


if __name__ == "__main__":
    unittest.main()
