from pathlib import Path

import moonyz


def test_the_bot_never_uses_the_experiments():
    code = Path(moonyz.__file__).parent.rglob("*.py")
    assert [path.name for path in code if "moonyz_research" in path.read_text()] == []
