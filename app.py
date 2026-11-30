from html import escape
import streamlit as st
from nlp_logic import MAX_CHARS, InputTooLongError, analyze_JLPT
from furigana import split_furigana
from ui_text import LANGUAGES, UI


OUTPUT_CSV = "data/vocabulary.csv"
AUTHOR = "Krittamet Supharatana"
REPO_URL = "https://github.com/lani1n/JLPT-detector"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sarabun:wght@400;600;700&family=Shippori+Mincho:wght@500;700&display=swap');

.block-container { max-width: 1120px; padding-top: 3rem; padding-bottom: 2.5rem; }

.stApp p, .stApp label, .stApp button, .stApp textarea {
    font-family: 'Sarabun', 'Hiragino Sans', 'Noto Sans JP', sans-serif;
}
.stApp h1, .stApp h3, .stApp textarea, .word {
    font-family: 'Shippori Mincho', 'Sarabun', serif !important;
}
.stApp textarea { font-size: 1.1rem; line-height: 1.9; }

.byline { color: #52647B; margin: -0.5rem 0 0; }

.translation {
    height: 490px; overflow-y: auto; white-space: pre-wrap;
    background: #FFFFFF; border: 1px solid #D3DDE7; border-radius: 8px;
    padding: 1rem 1.2rem; font: 1.1rem/1.9 'Sarabun', sans-serif;
}
.translation.empty { color: #6B7C92; }

.entries { background: #FFFFFF; border: 1px solid #D3DDE7; border-radius: 8px; }
.entry {
    display: grid; grid-template-columns: minmax(9rem, 1fr) 2fr 3rem;
    gap: 1rem; align-items: center; padding: 0.8rem 1.2rem;
}
.entry + .entry { border-top: 1px solid #E3EAF1; }
.word { font-size: 1.7rem; line-height: 2; overflow-wrap: anywhere; }
.word rt { font-size: 0.75rem; color: #52647B; }
.meaning { font: 1.05rem/1.7 'Sarabun', sans-serif; }
.example { grid-column: 1 / -1; font-size: 1.05rem; line-height: 1.9; }
.example b { font-weight: 700; }

/* Darker means harder. N0 is unofficial, so it has its own colour. */
.level {
    text-align: center; border-radius: 4px; padding: 0.15rem 0;
    font: 700 0.9rem 'Sarabun', sans-serif;
}
.N5 { background: #E4EEF9; color: #17263D; }
.N4 { background: #C3D9F1; color: #17263D; }
.N3 { background: #8FB5E3; color: #17263D; }
.N2 { background: #3A6DAE; color: #FFFFFF; }
.N1 { background: #1B3A66; color: #FFFFFF; }
.N0 { background: #8C2F45; color: #FFFFFF; }

.footer {
    margin-top: 3.5rem;
    padding-top: 1.25rem;
    border-top: 1px solid #D3DDE7;
    color: #52647B;
    font: 0.9rem/1.7 'Sarabun', sans-serif;
}
.footer p { margin: 0 0 0.35rem; }
.footer a { color: #3A6DAE; text-decoration: none; }
.footer a:hover { text-decoration: underline; }

@media (max-width: 640px) {
    .translation { height: auto; min-height: 10rem; max-height: 28rem; }
    .entry { grid-template-columns: 1fr 3rem; }
    .meaning { grid-column: 1 / -1; grid-row: 2; }
}
</style>
"""

FOOTER_HTML = f"""
<footer class="footer">
    <p>
        <strong>JLPT Detector (V4)</strong> · {escape(AUTHOR)} ·
        <a href="{REPO_URL}" target="_blank" rel="noopener noreferrer">GitHub Repository</a>
    </p>
    <p>
        <strong>Notes:</strong> All JLPT levels (including N0) are unofficial.
        Submitted text is processed via Google's Gemini API; verify translations and readings before studying.
    </p>
    <p>
        <strong>Credits &amp; Resources:</strong>
        JLPT vocabulary from <a href="https://github.com/Bluskyo/JLPT_Vocabulary" target="_blank" rel="noopener noreferrer">JLPT_Vocabulary</a>
        (Isak Mikalsen) &amp; <a href="https://www.tanos.co.uk/jlpt/" target="_blank" rel="noopener noreferrer">Tanos</a> (Jonathan Waller, CC BY) ·
        N0 test data from <a href="https://www.edrdg.org/jmdict/j_jmdict.html" target="_blank" rel="noopener noreferrer">JMdict</a> (EDRDG) ·
        Old character forms from <a href="https://github.com/hakatashi/kyujitai.js" target="_blank" rel="noopener noreferrer">kyujitai.js</a> ·
        Built with Google Gemini &amp; Streamlit
    </p>
</footer>
"""


def headword(expression, reading):
    """Show furigana over the kanji only, not over the kana."""
    segments = split_furigana(expression, reading) or [(expression, None)]

    return "".join(
        f"<ruby>{escape(text)}<rt>{escape(furigana)}</rt></ruby>"
        if furigana else escape(text)
        for text, furigana in segments
    )


def highlight(sentence, surface):
    """Escape the sentence and make the mined word bold."""
    before, found, after = sentence.partition(surface)

    if not found:
        return escape(sentence)

    return f"{escape(before)}<b>{escape(found)}</b>{escape(after)}"


def vocabulary_list(df):
    entries = "".join(
        f"<div class='entry'>"
        f"<div class='word' lang='ja'>{headword(row.expression, row.reading)}</div>"
        f"<div class='meaning' lang='th'>{escape(row.definition)}</div>"
        f"<div class='level {escape(row.jlpt)}'>{escape(row.jlpt)}</div>"
        f"<div class='example' lang='ja'>"
        f"{highlight(row.example, row.surface)}</div>"
        f"</div>"
        for row in df.itertuples()
    )

    return f"<div class='entries'>{entries}</div>"


st.set_page_config(page_title="JLPT Detector", page_icon="📘", layout="wide")
st.html(CSS)

# Header
title_column, language_column = st.columns([3, 2], vertical_alignment="bottom")

with language_column:
    language = st.radio(
        "Interface language",
        list(LANGUAGES),
        horizontal=True,
        label_visibility="collapsed",
        key="language",
    )

ui = UI[LANGUAGES[language]]

with title_column:
    st.title("JLPT Detector", anchor=False)
    st.html(f"<p class='byline'>{escape(ui['tagline'])}<br>{AUTHOR}</p>")

# Input and translation
left, right = st.columns(2, gap="large")

with left:
    st.subheader(ui["japanese"], anchor=False)
    # No max_chars here: it would silently cut off pasted text
    text = st.text_area(
        "Japanese text",
        height=320,
        placeholder=ui["japanese_hint"],
        label_visibility="collapsed",
        key="japanese_input",
    )

    # Counted the same way as in analyze_JLPT
    length = len(text.strip())
    too_long = length > MAX_CHARS
    counter = ui["char_count"].format(count=length, limit=MAX_CHARS)

    if too_long:
        st.markdown(
            f":red[**{counter}** · "
            f"{ui['over_limit'].format(excess=length - MAX_CHARS)}]"
        )
    else:
        st.caption(counter)

# Settings and button stay under the input, also on a phone
with left:
    level_column, words_column = st.columns(2, gap="medium")

with level_column:
    level = st.selectbox(
        ui["level"], ["N5", "N4", "N3", "N2", "N1"], index=2, key="level"
    )

with words_column:
    max_words = st.slider(ui["max_words"], 5, 20, 20, key="max_words")

# Full width, one per row, so that long labels are not cut off
with left:
    include_adjacent_levels = st.toggle(
        ui["include_adjacent_levels"],
        value=True,
        key="include_adjacent_levels",
    )

if level == "N1":
    with left:
        include_n0 = st.toggle(ui["include_n0"], key="include_n0")
else:
    # Clear a previous N0 selection when the user changes away from N1.
    st.session_state["include_n0"] = False
    include_n0 = False

with left:
    clicked = st.button(
        ui["translate"], type="primary", width="stretch", key="run"
    )

with right:
    st.subheader(ui["thai"], anchor=False)
    # Filled after the analysis, so it never shows an old result
    translation_box = st.empty()

if clicked:
    st.session_state.pop("result", None)

    if not text.strip():
        st.warning(ui["empty_input"])
    elif too_long:
        st.error(ui["too_long"].format(limit=MAX_CHARS))
    else:
        try:
            with st.spinner(ui["analyzing"]):
                st.session_state["result"] = analyze_JLPT(
                    text,
                    OUTPUT_CSV,
                    level=level,
                    max_words=max_words,
                    no_N0_words=not include_n0,
                    include_adjacent_levels=include_adjacent_levels,
                    include_example=True,
                )
        except InputTooLongError:
            # Under the character limit but over the token limit
            st.error(ui["too_dense"])
        except Exception as error:
            st.error(f"{ui['error']}\n\n{error}")

result = st.session_state.get("result")

if result:
    translation_box.html(
        f"<div class='translation' lang='th'>{escape(result[0])}</div>"
    )
else:
    translation_box.html(
        f"<div class='translation empty'>{escape(ui['thai_hint'])}</div>"
    )

# Vocabulary
if result:
    df = result[1]
    st.subheader(ui["vocabulary"].format(count=len(df)), anchor=False)

    if df.empty:
        st.info(ui["no_words"])
    else:
        # The table and the CSV hold plain text, without the helper column
        export = df.drop(columns="surface")
        list_tab, table_tab = st.tabs([ui["list"], ui["table"]])

        with list_tab:
            st.html(vocabulary_list(df))

        with table_tab:
            st.dataframe(export, hide_index=True, width="stretch")

        st.download_button(
            ui["download"],
            data=export.to_csv(index=False).encode("utf-8-sig"),
            file_name="vocabulary.csv",
            mime="text/csv",
        )

# Footer
st.html(FOOTER_HTML)