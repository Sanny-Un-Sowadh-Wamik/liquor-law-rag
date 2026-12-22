import json

from liquorrag.corpus import Chunk
from liquorrag.generate import OpenAILLM


class Reply:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass

    def json(self):
        return {
            "choices": [{"message": {"content": self.text}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3},
        }


class Client:
    def __init__(self):
        self.sent = None

    def post(self, url, headers, content):
        self.sent = (url, json.loads(content))
        return Reply("You must display your licence. [1]")


def chunk():
    values = {f: "" for f in Chunk.__dataclass_fields__}
    values.update(title="Signs", heading="Display", text="You must display your licence.")
    return Chunk(**values)


def test_openai_adapter_sends_sources_and_counts_usage():
    client = Client()
    llm = OpenAILLM(model="test-model", client=client)
    assert llm.generate("Do I display it?", [chunk()]) == "You must display your licence. [1]"
    url, body = client.sent
    assert url.endswith("/chat/completions") and body["model"] == "test-model"
    assert "You must display your licence." in body["messages"][1]["content"]
    assert llm.usage == {"input": 10, "output": 3, "calls": 1}
