"""The stale progress-prompt filter must survive a turn with an image.

Agent._run drops an earlier run's progress prompt from the history by testing
each user turn's content against a set of prompt strings. A user turn with
list content, such as one carrying an image attachment, must not be tested for
membership in that set: a list is unhashable, and `list in set` raised
`TypeError: unhashable type: 'list'` before any request, so every image turn
through `one -p --image` failed.
"""

from onecli import media, progress_policy
from onecli.agent import Agent
from onecli.providers.base import Turn


def test_an_image_turn_reaches_the_model_and_the_stale_prompt_still_goes(tmp_path):
    image = tmp_path / "probe.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n")
    seen = []

    class Model:
        def chat(self, messages, tools=None, **kwargs):
            seen.append([dict(m) for m in messages])
            return Turn(text="a red circle", finish_reason="stop")

    earlier = [{"role": "user", "content": progress_policy.PROMPT},
               {"role": "user", "content": [{"type": "text", "text": "an earlier image"}]},
               {"role": "assistant", "content": "noted"}]
    agent = Agent(Model(), str(tmp_path), progress_policy={"enabled": False})
    result = agent.run("describe", messages=earlier,
                       attachments=[media.Attachment("image", str(image), "image/png")])

    assert result.text == "a red circle"
    sent = seen[-1]
    assert not any(m.get("content") == progress_policy.PROMPT for m in sent)
    turns = [m["content"] for m in sent
             if m.get("role") == "user" and isinstance(m.get("content"), list)]
    assert [b.get("text") for b in turns[0]] == ["an earlier image"]
    assert media.blocks_of(turns[-1]), "the new turn keeps its image block"
