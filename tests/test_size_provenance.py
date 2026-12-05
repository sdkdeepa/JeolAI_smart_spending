"""A size counts only if the shopper said it; the model must not pick one."""
import os

import pytest

os.environ.setdefault("GOOGLE_CLOUD_PROJECT", "test-project")

from google.genai import types  # noqa: E402

from backend import db, gemini_client  # noqa: E402


def user(text):
    return types.Content(role="user", parts=[types.Part.from_text(text=text)])


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "shop_agent.db")
    db.init_db()


def sized_product():
    return db.resolve_product("Cascade Women's Rain Jacket")


@pytest.mark.parametrize(
    "size,messages,expected",
    [
        ("M", ["Add all the items in the outfit to my cart. Checkout."], False),
        ("M", ["Build me a women's Yosemite November outfit under $600."], False),
        ("M", ["M"], True),
        ("M", ["Size M please"], True),
        ("M", ["I'll take a medium"], True),
        ("M", ["I'm looking for a jacket"], False),
        ("10", ["Is Summit GTX available in size 10?"], True),
        ("10", ["Size 10"], True),
        ("10", ["Hiking boots under $100"], False),
        ("2", ["Add 2 jackets"], False),
        ("XL", ["add the jacket in xl"], True),
        ("32", ["pants, waist 32"], True),
        ("32", ["budget is $320"], False),
    ],
)
def test_size_stated_by_user(size, messages, expected):
    assert gemini_client._size_stated_by_user(size, messages) is expected


def test_model_chosen_size_is_dropped_and_tool_asks():
    product = sized_product()
    contents = [user("Add all the items in the outfit to my cart. Checkout.")]
    args = {"product_name": product["name"], "quantity": 1, "size": "M"}

    cleaned = gemini_client._enforce_user_size("s1", "update_cart", args, contents)

    assert "size" not in cleaned
    result = db.update_cart("s1", cleaned["product_name"], 1, "add", cleaned.get("size"))
    assert result["status"] == "needs_input"
    cart = db.get_cart("s1")
    assert not (cart.get("items") or cart.get("cart") or [])


def test_size_the_shopper_gave_is_kept():
    product = sized_product()
    contents = [user("Add the rain jacket"), user("M")]
    args = {"product_name": product["name"], "quantity": 1, "size": "M"}

    assert gemini_client._enforce_user_size("s1", "update_cart", args, contents) == args


def test_one_size_items_are_untouched():
    contents = [user("add it")]
    args = {"product_name": "anything not sized", "quantity": 1, "size": "M"}
    assert gemini_client._enforce_user_size("s1", "update_cart", args, contents) == args


def test_approved_checkout_does_not_run_when_size_missing(monkeypatch):
    """Gated tier: add + checkout paused together; approval must not order a guessed size."""
    product = sized_product()
    messages = [user("Add all the items in the outfit to my cart. Checkout.")]
    pending = [
        {
            "name": "update_cart",
            "args": {"product_name": product["name"], "quantity": 1, "size": "M"},
        },
        {"name": "checkout", "args": {}},
    ]
    ran = []
    real_run_tool = gemini_client._run_tool

    def spy(session_id, name, args):
        ran.append((name, dict(args)))
        return real_run_tool(session_id, name, args)

    monkeypatch.setattr(gemini_client, "_run_tool", spy)
    monkeypatch.setattr(gemini_client, "_agent_loop", lambda *a, **k: {"status": "ok"})

    gemini_client.resume_after_approval("s1", "model", messages, "checkout", True, pending)

    assert [name for name, _ in ran] == ["update_cart"]
    assert "size" not in ran[0][1]
    tool_reply = messages[-1].parts
    checkout_reply = tool_reply[1].function_response.response["result"]
    assert checkout_reply["status"] == "blocked"
