from __future__ import annotations

import contextvars

import pytest

from rea_video.i18n import LangDict, T, lang, model_name, set_lang, shot_ids
from rea_video.util import ContextThreadPoolExecutor
from rea_video.vlm import prompt_lang_note


def test_i18n_helpers_and_lang_dict():
    d = LangDict(zh={"cut": "硬切"}, en={"cut": "hard cut"})
    token_prev = lang()
    try:
        set_lang("zh")
        assert T("中文", "English") == "中文"
        assert d["cut"] == "硬切"
        assert model_name("Seedance 2.0（字节）") == "Seedance 2.0（字节）"

        set_lang("en")
        assert T("中文", "English") == "English"
        assert d["cut"] == "hard cut"
        assert model_name("Seedance 2.0（字节）") == "Seedance 2.0"
        assert shot_ids([1, 2, 3, 5, 8, 9]) == "#1–#3, #5, #8, #9"
    finally:
        set_lang(token_prev)

    with pytest.raises(ValueError):
        set_lang("fr")


def test_context_thread_pool_propagates_report_language():
    prev = lang()
    try:
        set_lang("en")
        with ContextThreadPoolExecutor(max_workers=4) as pool:
            f_submit = pool.submit(lambda: (lang(), T("中文", "English"), bool(prompt_lang_note())))
            mapped = list(pool.map(lambda i: (i, lang(), T("甲", "A")), range(6)))

        assert f_submit.result() == ("en", "English", True)
        assert mapped == [(i, "en", "A") for i in range(6)]

        # Also verify isolated contexts submitted from separate callers never bleed into one another
        def run_in(target_lang: str) -> list[str]:
            ctx = contextvars.copy_context()

            def _inner():
                set_lang(target_lang)
                with ContextThreadPoolExecutor(max_workers=2) as pool:
                    return list(pool.map(lambda _: lang(), range(4)))

            return ctx.run(_inner)

        assert run_in("zh") == ["zh"] * 4
        assert run_in("en") == ["en"] * 4
    finally:
        set_lang(prev)
